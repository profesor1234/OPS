/*
 * opstan_miner.cpp  –  Opstan GPU Miner  (Linux / vast.ai)
 *
 * Supports: RTX 20xx (sm_75), RTX 30xx (sm_86), RTX 40xx (sm_89)
 *           GTX 10xx (sm_61) also included in fat binary
 *
 * Protocol (captured via tcp_proxy):
 *   hello:     {"account":"<addr>","agent":"opstan-miner/0.4","op":"hello"}
 *   job:       {"op":"job","job":{...}}
 *   submit:    {"job_id":"<id>","nonce":<uint64>,"op":"submit"}
 *   telemetry: {"hashrate_hs":<float>,"op":"telemetry"}
 *
 * Build: make  (inside vast.ai container)
 * Usage: ./opstan_miner <host> <port> <account>
 */

#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netdb.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <string>
#include <thread>
#include <mutex>
#include <atomic>
#include <vector>
#include <set>

// ── CUDA forward declarations ─────────────────────────────────────────────────
extern "C" void cuda_set_job(
    const uint8_t* pre252,
    const uint8_t* share_target);

extern "C" uint32_t cuda_mine(
    const uint8_t* pre252,
    const uint8_t* share_target,
    uint64_t nonce_start,
    uint32_t count,
    uint64_t* out_nonces,
    uint32_t max_nonces);

// ── Platform helpers ──────────────────────────────────────────────────────────
static uint64_t now_ms()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static void sleep_ms(int ms){ usleep(ms * 1000); }

// ── Hex helpers ───────────────────────────────────────────────────────────────
static uint8_t hc(char c){
    if(c>='0'&&c<='9') return c-'0';
    if(c>='a'&&c<='f') return c-'a'+10;
    if(c>='A'&&c<='F') return c-'A'+10;
    return 0;
}
static void hex2bytes(const char* hex, uint8_t* out, int n){
    for(int i=0;i<n;i++) out[i]=(hc(hex[i*2])<<4)|hc(hex[i*2+1]);
}

// ── Tiny JSON helpers ─────────────────────────────────────────────────────────
static std::string jstr(const std::string& j, const char* key){
    std::string sk="\""; sk+=key; sk+="\"";
    size_t p=j.find(sk); if(p==std::string::npos) return "";
    p=j.find(':',p+sk.size()); if(p==std::string::npos) return "";
    p=j.find('"',p+1); if(p==std::string::npos) return "";
    size_t e=j.find('"',p+1); if(e==std::string::npos) return "";
    return j.substr(p+1,e-p-1);
}
static std::string jval(const std::string& j, const char* key){
    std::string sk="\""; sk+=key; sk+="\"";
    size_t p=j.find(sk); if(p==std::string::npos) return "";
    p=j.find(':',p+sk.size()); if(p==std::string::npos) return "";
    p=j.find_first_not_of(" \t",p+1); if(p==std::string::npos) return "";
    if(j[p]=='"') return jstr(j,key);
    size_t e=j.find_first_of(",}]",p);
    return e!=std::string::npos ? j.substr(p,e-p) : j.substr(p);
}
static std::string jobj(const std::string& j, const char* key){
    std::string sk="\""; sk+=key; sk+="\":";
    size_t p=j.find(sk); if(p==std::string::npos) return "";
    p+=sk.size(); p=j.find('{',p); if(p==std::string::npos) return "";
    int depth=1; size_t s=p+1;
    while(s<j.size()&&depth>0){
        if(j[s]=='{')depth++; else if(j[s]=='}')depth--; s++;
    }
    return j.substr(p,s-p);
}

// ── PoW v1 preimage (252 bytes) ───────────────────────────────────────────────
static void encode_pow_v1(
    uint8_t out[252],
    uint32_t version, uint64_t height,
    const uint8_t prev_hash[32], uint64_t timestamp,
    const uint8_t target[32], uint64_t nonce,
    const uint8_t extra[32], const uint8_t miner[32],
    const uint8_t merkle_tx[32], const uint8_t merkle_pub[32],
    const uint8_t merkle_priv[32])
{
    memset(out,0,252);
    memcpy(out+  0,&version,   4);
    memcpy(out+  4,&height,    8);
    memcpy(out+ 12,prev_hash, 32);
    memcpy(out+ 44,&timestamp, 8);
    memcpy(out+ 52,target,    32);
    memcpy(out+ 84,&nonce,     8);
    memcpy(out+ 92,extra,     32);
    memcpy(out+124,miner,     32);
    memcpy(out+156,merkle_tx, 32);
    memcpy(out+188,merkle_pub,32);
    memcpy(out+220,merkle_priv,32);
}

// ── Job ───────────────────────────────────────────────────────────────────────
struct Job {
    std::string job_id;
    uint8_t     pre252[252];
    uint8_t     share_target[32];
    bool        valid=false;
};

static Job parse_job(const std::string& msg){
    Job j;
    if(jstr(msg,"op")!="job") return j;
    std::string jo=jobj(msg,"job"); if(jo.empty()) return j;

    j.job_id           = jstr(jo,"job_id");
    uint32_t version   = (uint32_t)atoll(jval(jo,"version").c_str());
    uint64_t height    = (uint64_t)strtoull(jval(jo,"height").c_str(),nullptr,10);
    uint64_t timestamp = (uint64_t)strtoull(jval(jo,"timestamp").c_str(),nullptr,10);

    std::string ph    = jstr(jo,"prev_hash_be_hex");
    std::string tgt   = jstr(jo,"target_be_hex");
    std::string stgt  = jstr(jo,"share_target_be_hex");
    std::string extra = jstr(jo,"extra_ascii32");
    std::string miner = jstr(jo,"miner_addr_hex32");
    std::string mtx   = jstr(jo,"merkle_tx_be_hex");
    std::string mpub  = jstr(jo,"merkle_pub_be_hex");
    std::string mpriv = jstr(jo,"merkle_priv_be_hex");

    if(ph.size()!=64||tgt.size()!=64||stgt.size()!=64||
       extra.size()!=32||miner.size()!=64||
       mtx.size()!=64||mpub.size()!=64||mpriv.size()!=64){
        fprintf(stderr,"[JOB] Bad field sizes\n"); return j;
    }

    uint8_t prev_hash[32],target[32],merkle_tx[32],merkle_pub[32],merkle_priv[32];
    uint8_t miner_addr[32],extra32[32];
    hex2bytes(ph.c_str(),   prev_hash,  32);
    hex2bytes(tgt.c_str(),  target,     32);
    hex2bytes(stgt.c_str(), j.share_target, 32);
    hex2bytes(miner.c_str(),miner_addr, 32);
    hex2bytes(mtx.c_str(),  merkle_tx,  32);
    hex2bytes(mpub.c_str(), merkle_pub, 32);
    hex2bytes(mpriv.c_str(),merkle_priv,32);
    memcpy(extra32,extra.c_str(),32);

    // Sanity: share_target must not be all zeros
    bool ok=false;
    for(int i=0;i<32;i++) if(j.share_target[i]){ok=true;break;}
    if(!ok){ fprintf(stderr,"[JOB] share_target is zero!\n"); return j; }

    encode_pow_v1(j.pre252,version,height,prev_hash,timestamp,target,
                  0,extra32,miner_addr,merkle_tx,merkle_pub,merkle_priv);

    // Print diagnostics
    fprintf(stderr,"[JOB] share_target: ");
    for(int i=0;i<32;i++) fprintf(stderr,"%02x",j.share_target[i]);
    fprintf(stderr,"\n[JOB] pre252[0..11]: ");
    for(int i=0;i<12;i++) fprintf(stderr,"%02x",j.pre252[i]);
    fprintf(stderr," (ver+height)\n");

    j.valid=true;
    return j;
}

// ── TCP helpers (POSIX) ───────────────────────────────────────────────────────
static int tcp_connect(const char* host, int port)
{
    struct addrinfo hints={},*res=nullptr;
    hints.ai_family=AF_INET; hints.ai_socktype=SOCK_STREAM;
    char ps[16]; snprintf(ps,16,"%d",port);
    if(getaddrinfo(host,ps,&hints,&res)!=0) return -1;
    int s=::socket(res->ai_family,res->ai_socktype,res->ai_protocol);
    if(s<0){freeaddrinfo(res);return -1;}
    if(::connect(s,res->ai_addr,(socklen_t)res->ai_addrlen)!=0){
        freeaddrinfo(res);close(s);return -1;
    }
    freeaddrinfo(res);
    // Set receive timeout 500ms
    struct timeval tv; tv.tv_sec=0; tv.tv_usec=500000;
    setsockopt(s,SOL_SOCKET,SO_RCVTIMEO,(const char*)&tv,sizeof(tv));
    return s;
}
static bool send_line(int s, const std::string& msg){
    std::string l=msg+"\n";
    return ::send(s,l.c_str(),l.size(),MSG_NOSIGNAL)==(ssize_t)l.size();
}

// ── Globals ───────────────────────────────────────────────────────────────────
static std::mutex        g_job_mu;
static Job               g_job;
static std::atomic<bool> g_new_job{false};
static std::atomic<uint64_t> g_hashes{0};
static std::atomic<bool> g_running{true};

struct ShareQ {
    std::mutex mu;
    std::vector<std::pair<std::string,uint64_t>> q;
    std::set<uint64_t> submitted;
    void push(const std::string& jid, uint64_t n){
        std::lock_guard<std::mutex> lk(mu);
        if(!submitted.count(n)){ q.push_back({jid,n}); submitted.insert(n); }
    }
    bool pop(std::string& jid, uint64_t& n){
        std::lock_guard<std::mutex> lk(mu);
        if(q.empty()) return false;
        jid=q.front().first; n=q.front().second; q.erase(q.begin()); return true;
    }
    void clear(){
        std::lock_guard<std::mutex> lk(mu); q.clear(); submitted.clear();
    }
} g_shares;

// ── Network thread ────────────────────────────────────────────────────────────
static void net_thread(const char* host, int port, const char* account)
{
    while(g_running){
        fprintf(stderr,"[NET] Connecting %s:%d ...\n",host,port);
        int s=tcp_connect(host,port);
        if(s<0){ fprintf(stderr,"[NET] Failed, retry 5s\n"); sleep_ms(5000); continue; }

        char hello[512];
        snprintf(hello,sizeof(hello),
            "{\"account\":\"%s\",\"agent\":\"opstan-miner/0.4\",\"op\":\"hello\"}",account);
        send_line(s,hello);
        fprintf(stderr,"[NET] hello sent\n");

        std::string rbuf;
        uint64_t last_telem=now_ms();
        uint64_t last_telem_tick=now_ms();
        uint64_t prev_h=0;

        while(g_running){
            // Send pending shares
            std::string sjid; uint64_t nonce;
            while(g_shares.pop(sjid,nonce)){
                char sub[256];
                snprintf(sub,sizeof(sub),
                    "{\"job_id\":\"%s\",\"nonce\":%llu,\"op\":\"submit\"}",
                    sjid.c_str(),(unsigned long long)nonce);
                send_line(s,sub);
                fprintf(stderr,"[NET] submit job=%s nonce=%llu\n",
                    sjid.c_str(),(unsigned long long)nonce);
            }

            // Telemetry every 10s
            uint64_t now=now_ms();
            if(now-last_telem>=10000){
                uint64_t cur=g_hashes.load();
                double elapsed=(now-last_telem_tick)/1000.0;
                double hs=(double)(cur-prev_h)/elapsed;
                prev_h=cur; last_telem=now; last_telem_tick=now;
                char tel[128];
                snprintf(tel,sizeof(tel),"{\"hashrate_hs\":%.2f,\"op\":\"telemetry\"}",hs);
                send_line(s,tel);
                fprintf(stderr,"[GPU] %.2f MH/s  total=%.3f GH\n",
                    hs/1e6,(double)g_hashes.load()/1e9);
            }

            // Receive
            char tmp[8192]; ssize_t n=::recv(s,tmp,sizeof(tmp)-1,0);
            if(n<=0){
                if(errno==EAGAIN||errno==EWOULDBLOCK) continue;
                fprintf(stderr,"[NET] Disconnected\n"); break;
            }
            tmp[n]=0; rbuf+=tmp;

            size_t pos;
            while((pos=rbuf.find('\n'))!=std::string::npos){
                std::string line=rbuf.substr(0,pos); rbuf.erase(0,pos+1);
                if(!line.empty()&&line.back()=='\r') line.pop_back();
                if(line.empty()) continue;
                fprintf(stderr,"[RX] %s\n",line.c_str());

                std::string op=jstr(line,"op");
                if(op=="job"){
                    fprintf(stderr,"[JOB_RAW] %s\n",line.c_str());
                    Job j=parse_job(line);
                    if(j.valid){
                        std::lock_guard<std::mutex> lk(g_job_mu);
                        g_job=j; g_new_job=true; g_shares.clear();
                        fprintf(stderr,"[JOB] %s  height=%s\n",
                            j.job_id.c_str(),
                            jval(jobj(line,"job"),"height").c_str());
                    }
                } else if(op=="accepted"){
                    std::string kind=jstr(line,"kind");
                    fprintf(stderr,"[POOL] *** ACCEPTED *** kind=%s diff=%.4f  round=%s\n",
                        kind.c_str(),
                        atof(jval(line,"credit_diff1").c_str()),
                        jstr(line,"round_id").c_str());
                } else if(op=="rejected"||op=="error"){
                    fprintf(stderr,"[POOL] REJECTED: code=%s msg=%s\n",
                        jstr(line,"code").c_str(), jstr(line,"message").c_str());
                } else if(op=="welcome"){
                    fprintf(stderr,"[NET] session=%s\n",jstr(line,"session").c_str());
                }
            }
        }
        close(s);
        fprintf(stderr,"[NET] Reconnect in 3s\n");
        sleep_ms(3000);
    }
}

// ── Main mining loop ──────────────────────────────────────────────────────────
// 32M nonces per batch — good balance for all GPU generations
// RTX 3090: ~8GH/s → batch ~4ms
// RTX 4090: ~14GH/s → batch ~2ms (increase BATCH to 1<<26 if desired)
// RTX 2080: ~4GH/s → batch ~8ms
static const uint32_t BATCH = 1u << 25;

int main(int argc, char** argv)
{
    if(argc<4){
        fprintf(stderr,
            "Usage: ./opstan_miner <host> <port> <account>\n"
            "Example: ./opstan_miner 188.137.225.141 4444 e64791b8...\n");
        return 1;
    }
    const char* host=argv[1]; int port=atoi(argv[2]); const char* acct=argv[3];

    fprintf(stderr,"=== Opstan GPU Miner v0.4 (Linux / vast.ai) ===\n");
    fprintf(stderr,"Pool:    %s:%d\n",host,port);
    fprintf(stderr,"Account: %.20s...\n\n",acct);

    std::thread nt(net_thread,host,port,acct);
    nt.detach();

    fprintf(stderr,"Waiting for first job...\n");
    while(!g_new_job&&g_running) sleep_ms(100);

    // Session-based nonce partitioning: upper 24 bits = session window
    // Each new job advances the window to guarantee no nonce reuse
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
    uint64_t session_tag = ((uint64_t)ts.tv_nsec ^ ((uint64_t)ts.tv_sec<<20)
                           ^ ((uint64_t)getpid()<<32)) & 0xFFFFFF0000000000ULL;
    uint64_t cursor = session_tag;
    std::string current_job_id;
    Job job;

    uint64_t found_nonces[1024];

    while(g_running){
        if(g_new_job){
            std::lock_guard<std::mutex> lk(g_job_mu);
            Job new_job=g_job; g_new_job=false;
            bool genuinely_new=(new_job.job_id!=current_job_id);
            job=new_job;

            if(genuinely_new){
                session_tag += 0x0000010000000000ULL;
                session_tag &= 0xFFFFFF0000000000ULL;
                cursor=session_tag;
                current_job_id=new_job.job_id;
                cuda_set_job(job.pre252,job.share_target);
                fprintf(stderr,"[GPU] NEW block job=%s  start=%016llx\n",
                    new_job.job_id.c_str(),(unsigned long long)cursor);
            } else {
                cuda_set_job(job.pre252,job.share_target);
                fprintf(stderr,"[GPU] JOB REFRESH (cursor continues at %016llx)\n",
                    (unsigned long long)cursor);
            }
        }
        if(!job.valid){ sleep_ms(100); continue; }

        uint32_t num_found=cuda_mine(
            job.pre252, job.share_target,
            cursor, BATCH, found_nonces, 1024);
        g_hashes+=BATCH;
        cursor+=BATCH;

        for(uint32_t i=0;i<num_found;i++){
            fprintf(stderr,"[GPU] *** SHARE nonce=%llu (0x%016llx) ***\n",
                (unsigned long long)found_nonces[i],
                (unsigned long long)found_nonces[i]);
            g_shares.push(job.job_id,found_nonces[i]);
        }
    }
    return 0;
}
