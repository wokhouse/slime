// Standalone: -DRF_PREP_TEST_STUBS slime_prep.cpp test_prep.cpp
// Integration: omit the define and link slime_geom.cpp instead.
#include "slime_types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>

#ifdef RF_PREP_TEST_STUBS
namespace slime {
Pt transform_pt(int64_t x, int64_t y, int64_t x0, int64_t y0, double a0,
                int64_t x1, int64_t y1, double a1) {
    const double a = (a0 - a1) * PI / 180;
    return {x1 + std::llround(std::cos(a)*(x-x0) - std::sin(a)*(y-y0)),
            y1 + std::llround(std::sin(a)*(x-x0) + std::cos(a)*(y-y0))};
}
Pt part_pad_xy_at(const PartSpec& p, const PadSpec& pad, const Pose& q) {
    return transform_pt(pad.x0_nm, pad.y0_nm, p.x0_nm, p.y0_nm, p.ang0_deg,
                        q.x_nm, q.y_nm, q.ang_deg);
}
} // namespace slime
#endif

namespace {
using namespace slime;
using Pin = std::pair<int, int>;

void check(bool ok, const char* label) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

int64_t nm(double mm) { return std::llround(mm * NM); }

Poly rect(double x, double y, double w, double h) {
    Poly poly;
    Box b{nm(x-w/2), nm(y-h/2), nm(x+w/2), nm(y+h/2)};
    poly.outer = {{b.x0,b.y0}, {b.x1,b.y0}, {b.x1,b.y1}, {b.x0,b.y1}};
    poly.bbox = b;
    poly.area_mm2 = w*h;
    return poly;
}

PartSpec& add(BoardData& b, std::string ref, int pads, double x, double y,
              double side = 4, bool fixed = false) {
    const int id = b.parts.size();
    auto& p = b.parts.emplace_back();
    p.id = id;
    p.ref = std::move(ref);
    p.x0_nm = nm(x);
    p.y0_nm = nm(y);
    p.court0 = rect(x,y,side,side);
    p.fixed = fixed;
    p.is_two_pin = pads == 2;
    for (int j = 0; j < pads; ++j) {
        auto& pad = p.pads.emplace_back();
        pad.index = j;
        pad.num = std::to_string(j+1);
        pad.x0_nm = nm(x + ((j%4 == 2) - (j%4 == 3)) * 0.45 * side);
        pad.y0_nm = nm(y + ((j%4 == 1) - (j%4 == 0)) * 0.45 * side);
    }
    return p;
}

void net(BoardData& b, std::string name, int tier, double weight, std::vector<Pin> pins) {
    const int id = b.nets.size();
    for (auto [i,j] : pins) {
        auto& pad = b.parts.at(i).pads.at(j);
        pad.net_id = id;
        pad.net_name = name;
    }
    b.nets.push_back({id,std::move(name),tier,weight,0.21,std::move(pins)});
}

void conditioning() {
    BoardData b;
    b.edge_polys = {rect(8,22,30,40)};
    add(b,"U1",12,5,6); add(b,"L1",2,8,6); add(b,"Cboot",2,7,8);
    add(b,"J1",5,2,6,3,true); add(b,"R1",2,8,9); add(b,"C1",2,9,5);
    add(b,"U2",8,14,8); add(b,"C2",2,11,8); add(b,"D1",2,14,4);
    net(b,"/pmic/SW1",3,1,{{0,0},{1,0},{2,0}});
    net(b,"BOOT",1,10,{{0,1},{2,1}});
    net(b,"DP_P",3,1,{{0,2},{3,0}}); net(b,"DP_N",3,1,{{0,3},{3,1}});
    net(b,"VCC",1,8,{{0,4},{5,0}}); net(b,"SCLK",3,1,{{0,5},{6,0}});
    net(b,"GND",1,20,{{3,2},{5,1},{7,1}});
    net(b,"RF_OUT",3,1,{{6,1},{7,0},{3,3}});
    net(b,"Net-(D1-K)",1,5,{{6,2},{8,0}});
    net(b,"BIAS",2,6,{{1,1},{4,0}});
    SolverConfig cfg;
    cfg.explicit_couples = {{3,1,4,4},{4,-1,99}};
    auto a = auto_condition_board(b,cfg);
    check(std::abs(a.scale_diag_mm-50)<1e-10,"outline diagonal in mm");
    for (auto& g : a.rigid_couples) std::sort(g.begin(),g.end());
    std::sort(a.rigid_couples.begin(),a.rigid_couples.end());
    check(a.rigid_couples == std::vector<std::vector<int>>{{0,1,2,4},{6,7,8}},
          "hot-loop + explicit union, no fixed connector or ordinary bypass");
    check(a.pin_edge_demand.size()==b.parts.size(),"pin demand by part");
    for (float v : a.pin_edge_demand[0]) check(v > 0,"four occupied edges");
    std::vector<int> seen(b.nets.size());
    for (const auto& br : a.branches) {
        check(br.part_a != br.part_b && br.width_mm == 0.21,"branch metadata");
        check(b.parts.at(br.part_a).pads.at(br.pad_a).net_id == br.net_id &&
              b.parts.at(br.part_b).pads.at(br.pad_b).net_id == br.net_id,"indexed endpoints");
        ++seen.at(br.net_id);
    }
    for (const auto& n : b.nets) check((seen[n.id]>0) == (n.name!="GND"),"critical branch extraction");
    for (int i=0; i<40; ++i) {
        const int id = b.parts.size();
        add(b,"R"+std::to_string(i+2),2,1,1);
        add(b,"R"+std::to_string(i+52),2,1,2);
        net(b,"A"+std::to_string(i),2,2+i,{{id,0},{id+1,0}});
    }
    a = auto_condition_board(b,cfg);
    check(a.branches.size()==32,"automatic branch cap");
    check(std::any_of(a.branches.begin(),a.branches.end(),[](const auto& br){return br.net_name=="BOOT";}),
          "branch cap retains critical loops");
    b.explicit_branches = {a.branches[0]};
    b.explicit_branches[0].id="manual";
    check(auto_condition_board(b,cfg).branches[0].id=="manual","manual branch priority");
}

void passive_matching() {
    BoardData b;
    add(b,"L1",2,13,5,1); add(b,"C1",2,14,5,1); add(b,"J1",2,16,5,2,true);
    add(b,"U1",4,8,5); add(b,"R1",2,11,5,1);
    net(b,"/radio/ANT",3,1,{{2,0},{0,1},{1,0}});
    net(b,"SWDIO",3,1,{{3,0},{4,0}});
    net(b,"RF_IN",3,2,{{3,2},{0,0}});
    // Some in-memory boards carry connectivity only on NetSpec.
    b.parts[3].pads[2].net_id=-1;
    b.parts[3].pads[2].net_name.clear();
    const auto a=auto_condition_board(b,{});
    check(a.rigid_couples==std::vector<std::vector<int>>{{0,1,3}},
          "passive matching network reaches radio but excludes antenna jack and SWDIO");
    check(a.pin_edge_demand[3][2]>0,"NetSpec-only edge demand");
}

void peeling() {
    BoardData b;
    add(b,"U1",8,1,1); add(b,"U2",8,19,1); add(b,"R1",2,3,2);
    add(b,"R2",2,5,2); add(b,"R3",2,17,1); add(b,"L1",2,7,1);
    add(b,"J1",3,9,2,3,true); add(b,"OPP_U3",5,12,1,3,true);
    add(b,"TP1",2,14,1,1,true); add(b,"C1",2,18,1);
    net(b,"x",1,2,{{0,0},{2,0}}); net(b,"y",3,2,{{2,1},{3,0}});
    net(b,"a",1,1,{{0,1},{4,0}}); net(b,"b",2,0.32,{{1,0},{4,1}});
    net(b,"z",3,1,{{0,2},{5,0}}); net(b,"q",3,0.319,{{7,1},{5,1}});
    net(b,"GND",1,50,{{9,1},{0,3}});
    std::vector<Pin> giant(21,{0,4}); giant[0]={9,0};
    net(b,"PLANE",1,50,std::move(giant));
    auto web = peel_circuit_web(b,{});
    check(web.all_nuclei == std::vector<int>{0,1,6,7},"ranked ICs, fixed and OPP_ anchors, not TP");
    const double h = 0.44/(1-0.44*0.88);
    check(std::abs(web.affinity[2][0]-h)<1e-10 && std::abs(web.affinity[3][0]-0.88*h)<1e-10,
          "exact coupled harmonic solve (backtracking walk)");
    check(web.owner1[4]==0 && web.owner2[4]==1 && web.is_bridge[4] && !web.is_bridge[5],
          "bridge threshold 0.32 inclusive, not 0.319");
    check(web.shell[0]==0 && web.shell[2]==1 && web.shell[4]==2 && web.shell[3]==3,
          "all four shell depths");
    check(web.owner1[9]==1 && web.shell[9]==3,"isolated nearest seed; ignore ground and giant nets");
    check(web.onion_members[0]==std::vector<int>{0,2,3,4,5},"onion membership");
    check(peel_circuit_web(b,{1,1,7,-1}).movable_nuclei==std::vector<int>{1},"explicit overrides");
    BoardData few;
    add(few,"C1",2,3,5);
    check(peel_circuit_web(few,{}).owner1.at(0)==-1,"no eligible nucleus");
    for (int i=0; i<10; ++i) {
        add(few,"U"+std::to_string(i),5,4,6);
        net(few,"test"+std::to_string(i),2,1+i,{{i+1,1},{0,1}});
    }
    check(peel_circuit_web(few,{}).movable_nuclei==std::vector<int>{10,9,8,7,6,5,4},
          "seven highest-degree nuclei");
}

StaticEnv grid(int nx=160,int ny=120) {
    StaticEnv e;
    e.sat_step=250000; e.sat_nx=nx; e.sat_ny=ny;
    e.static_grid.resize(size_t(nx)*ny);
    return e;
}

struct BoardCase {
    BoardData b;
    StaticEnv e;
    OnionWeb web;
    std::vector<double> demand;
};

BoardCase fixture(int count, bool clustered) {
    BoardCase f;
    f.e=grid();
    for (int y=0; y<f.e.sat_ny; ++y) for (int x=0; x<f.e.sat_nx; ++x)
        if ((x>=52 && x<78 && y>64 && y<97) || (x<27 && y<23)) f.e.static_grid[y*f.e.sat_nx+x]=1;
    std::vector<int> nuclei;
    for (int i=0; i<count; ++i) {
        const double s = 3+(i*3)%5;
        const double x = clustered ? 20 : 5+((i*13)%31);
        const double y = clustered ? 15 : 5+((i*7)%19);
        nuclei.push_back(2*i);
        add(f.b,"U"+std::to_string(i),8,x,y,s);
        add(f.b,"C"+std::to_string(i),2,x+3,y,2);
        net(f.b,"local"+std::to_string(i),1,7,{{2*i,0},{2*i+1,0}});
        f.demand.push_back(s*s+4);
    }
    f.web=peel_circuit_web(f.b,nuclei);
    return f;
}

// Reassign the returned power diagram independently. Optionally advance the
// original fixed-step Python baseline with identical samples and area targets.
double area_error(const BoardCase& f, PowerDiagramResult r, int lloyd_steps=0) {
    const int n=f.demand.size();
    const auto& e=f.e;
    const double total=std::accumulate(f.demand.begin(),f.demand.end(),0.0);
    for (int step=0;;++step) {
        std::vector<double> count(n), sx(n), sy(n);
        double samples=0;
        for (int y=0; y<e.sat_ny; y+=2) for (int x=0; x<e.sat_nx; x+=2) {
            if (e.static_grid[y*e.sat_nx+x]) continue;
            const double px=e.sat_x0+(x+0.5)*e.sat_step, py=e.sat_y0+(y+0.5)*e.sat_step;
            double best=1e100;
            int winner=-1;
            for (int i=0; i<n; ++i) {
                double dx=(px-r.cx_nm.at(i))/NM, dy=(py-r.cy_nm.at(i))/NM;
                double d=dx*dx+dy*dy-r.weight_mm2.at(i);
                if (d<best) { best=d; winner=i; }
            }
            ++count.at(winner); sx[winner]+=px; sy[winner]+=py; ++samples;
        }
        double l1=0;
        for (int i=0; i<n; ++i) {
            double diff=samples*f.demand[i]/total-count[i];
            l1+=std::abs(diff);
            if (step==lloyd_steps) continue;
            r.weight_mm2[i]+=0.35*0.25*diff;
            if (count[i]) {
                const auto& p=f.b.parts[f.web.movable_nuclei[i]];
                const double alpha=step<18 ? 0.60 : 0.45;
                r.cx_nm[i]=alpha*sx[i]/count[i]+(1-alpha)*p.x0_nm;
                r.cy_nm[i]=alpha*sy[i]/count[i]+(1-alpha)*p.y0_nm;
            }
        }
        if (step==lloyd_steps) return l1/samples;
    }
}

void transport() {
    for (auto [n,clustered] : {std::pair{2,false}, {5,false}, {7,true}}) {
        auto f=fixture(n,clustered);
        auto result=equilibrate_power_diagram_ot(f.b,f.e,f.web,42,12);
        auto base=equilibrate_power_diagram_ot(f.b,f.e,f.web,42,0);
        // Same deterministic perturbation on both arms, including coincident sites.
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> jitter(-0.15,0.15);
        for (int i=0; i<n; ++i) {
            base.cx_nm[i]+=jitter(rng)*NM;
            base.cy_nm[i]+=jitter(rng)*NM;
        }
        const double err=area_error(f,result), initial=area_error(f,base);
        const double lloyd=area_error(f,base,12);
        int at=1;
        while (at<12 && area_error(f,equilibrate_power_diagram_ot(f.b,f.e,f.web,42,at))>=0.01) ++at;
        std::printf("OT n=%d clustered=%d normalized L1 initial=%.6f%% Lloyd12=%.6f%% OT12=%.6f%% <1%% at=%d\n",
                    n,int(clustered),initial*100,lloyd*100,err*100,at);
        check(err<0.01 && err<lloyd,"OT error <1% and below fixed-step Lloyd");
        check(std::abs(std::accumulate(result.weight_mm2.begin(),result.weight_mm2.end(),0.0))<1e-7,
              "dual zero-mean gauge");
        auto repeat=equilibrate_power_diagram_ot(f.b,f.e,f.web,42,12);
        check(repeat.cx_nm==result.cx_nm && repeat.cy_nm==result.cy_nm &&
              repeat.weight_mm2==result.weight_mm2,"seed repeatability");
    }
    // A vertical bisector can move an entire pixel column in one jump.
    auto aligned=fixture(2,false);
    aligned.e=grid(60,48);
    aligned.b.parts[0].x0_nm=nm(3); aligned.b.parts[2].x0_nm=nm(12);
    aligned.b.parts[0].y0_nm=aligned.b.parts[2].y0_nm=nm(6);
    const double quantized=area_error(aligned,equilibrate_power_diagram_ot(aligned.b,aligned.e,aligned.web));
    std::printf("OT aligned normalized L1 %.6f%%\n",100*quantized);
    check(quantized<0.01,"aligned sites: split a sampled column");
    BoardData b;
    add(b,"U1",5,2,3); add(b,"J1",2,22,3,3,true);
    net(b,"a",2,4,{{0,0},{1,0}});
    auto web=peel_circuit_web(b,{});
    StaticEnv e=grid(10,10);
    std::fill(e.static_grid.begin(),e.static_grid.end(),1);
    auto r=equilibrate_power_diagram_ot(b,e,web);
    check(std::abs(r.cx_nm.at(0)/NM-(0.25*2+1.8*4*22)/(0.25+1.8*4))<1e-9 &&
          r.weight_mm2.at(0)==0,"blocked grid returns electrical Dirichlet solution");
    check(equilibrate_power_diagram_ot({},e,{}).cx_nm.empty(),"no movable sites");
}

BoardData bus_board() {
    BoardData b;
    add(b,"U1",8,15,12);
    add(b,"J1",8,4,12,4,true);
    for (int i=0; i<8; ++i) {
        // Reversing a right-edge bus onto the left edge requires 180 degrees.
        auto& u=b.parts[0].pads[i]; auto& j=b.parts[1].pads[i];
        u.x0_nm=nm(16.8); j.x0_nm=nm(5.8);
        u.y0_nm=nm(12+(i-3.5)*0.40); j.y0_nm=nm(12-(i-3.5)*0.40);
        net(b,"D"+std::to_string(i),2,2,{{0,i},{1,i}});
    }
    return b;
}

void orientation() {
    auto b=bus_board();
    const auto web=peel_circuit_web(b,{0});
    std::vector<Pose> q={{nm(15),nm(12),0},{nm(4),nm(12),0}};
    std::array<double,4> scores;
    for (int i=0; i<4; ++i) {
        q[0].ang_deg=i*90;
        scores[i]=score_nucleus_dps_pose(b,web,q,{0,1},{},0,q[0]);
    }
    std::printf("DPS 0/90/180/270 scores %.6f %.6f %.6f %.6f\n",
                scores[0],scores[1],scores[2],scores[3]);
    check(scores[2]<scores[0] && scores[2]<scores[1] && scores[2]<scores[3],
          "untwisted orientation faces fixed connector");
    // A planned peer uses the compact movable-nucleus order, not part IDs.
    b.parts[1].fixed=false;
    const auto planned=peel_circuit_web(b,{1,0});
    const std::vector<std::pair<double,double>> vor={{nm(24),nm(12)},{nm(15),nm(12)}};
    const auto score=[&](double ang, uint8_t placed){
        return score_nucleus_dps_pose(b,planned,q,{0,placed},vor,0,{nm(15),nm(12),ang});
    };
    check(score(0,0)<score(180,0) && score(0,1)>score(180,1),"placed pads override planned center");
    check(score_nucleus_dps_pose(b,planned,q,{0,0},{},0,q[0])==0,"no known targets");
}

void porosity() {
    auto b=bus_board(); auto e=grid();
    std::vector<Pose> q={{nm(15),nm(12),0},{nm(4),nm(12),0}};
    auto a=compute_porosity_field(b,e,q,{1,0});
    check(a.size()==e.static_grid.size() && *std::min_element(a.begin(),a.end())>=0 &&
          *std::max_element(a.begin(),a.end())<=1,"flat bounded margin field");
    const int east=48*e.sat_nx+68, north=39*e.sat_nx+60;
    check(a[east]>a[east+1] && a[east+1]>0 && a[east+2]==0 && a[north]==0 && a[east-1]==0,
          "two-cell falloff at populated edge only");
    q[0].ang_deg=90;
    a=compute_porosity_field(b,e,q,{1,0});
    check(a[north]>0 && a[east]==0,"rotated KiCad escape edge");
    const auto off=compute_porosity_field(b,e,q,{1,1},0);
    check(std::all_of(off.begin(),off.end(),[](float x){return x==0;}) &&
          compute_porosity_field(b,e,q,{0,0})==off,"disabled and unplaced");
}

void stress_transport() {
    std::mt19937 rng(935);
    std::uniform_real_distribution<double> u(0,1);
    double worst=0, sum=0;
    constexpr int trials=64;
    for (int j=0; j<trials; ++j) {
        auto f=fixture(2+j%6,false);
        for (size_t i=0; i<f.demand.size(); ++i) {
            auto& p=f.b.parts[2*i];
            const double x=2+36*u(rng), y=2+26*u(rng), s=2+6*u(rng);
            p.x0_nm=nm(x); p.y0_nm=nm(y);
            p.court0=rect(x,y,s,s);
            f.demand[i]=s*s+4;
        }
        if (j%3==0) {
            for (int y=0; y<f.e.sat_ny; ++y)
                for (int x=74; x<87; ++x) f.e.static_grid[y*f.e.sat_nx+x]=1;
        }
        const auto result=equilibrate_power_diagram_ot(f.b,f.e,f.web,j,12);
        const double err=area_error(f,result);
        if (err>=0.01) std::printf("OT stress outlier %d: %.6f%%\n",j,100*err);
        worst=std::max(err,worst); sum+=err;
    }
    std::printf("OT stress %d cases: mean L1 %.6f%% max %.6f%%\n",trials,100*sum/trials,100*worst);
    check(worst<0.01,"OT stress convergence");
}

template<class F>
void benchmark(const char* label,int repeats,F f) {
    using Clock=std::chrono::steady_clock;
    double sum=f();
    std::vector<double> ms;
    for (int batch=0; batch<9; ++batch) {
        auto t=Clock::now();
        for (int i=0; i<repeats; ++i) sum+=f();
        ms.push_back(std::chrono::duration<double,std::milli>(Clock::now()-t).count()/repeats);
    }
    std::sort(ms.begin(),ms.end());
    check(std::isfinite(sum),"finite benchmark output");
    std::printf("%-24s median %.6f ms/call  (9 batches x %d)\n",label,ms[4],repeats);
}

void timings() {
    auto f=fixture(7,true);
    BoardData b;
    for (int i=0; i<7; ++i) add(b,"U"+std::to_string(i),20,5+4*i,10);
    for (int i=7; i<128; ++i) {
        add(b,"R"+std::to_string(i),2,1+i%28,1+i%21,1);
        std::vector<Pin> pins={{i,0},{i%7,i/7}};
        if (i>7) pins.emplace_back(i-1,1);
        net(b,"N"+std::to_string(i),2,2,std::move(pins));
    }
    const SolverConfig cfg;
    const auto bus=bus_board();
    const auto web=peel_circuit_web(bus,{});
    const std::vector<Pose> poses={{nm(15),nm(12),180},{nm(4),nm(12),0}};
    const std::vector<uint8_t> placed={1,1};
    benchmark("condition 128 parts",200,[&]{ return auto_condition_board(b,cfg).branches.size(); });
    benchmark("peel 128 parts",200,[&]{ return peel_circuit_web(b,{}).affinity[80][0]; });
    benchmark("OT 7 sites 160x120",25,[&]{ return equilibrate_power_diagram_ot(f.b,f.e,f.web).weight_mm2[0]; });
    benchmark("DPS 8 wires 1 pose",2000,[&]{ return score_nucleus_dps_pose(bus,web,poses,placed,{},0,poses[0]); });
    benchmark("porosity 160x120",500,[&]{ return compute_porosity_field(bus,f.e,poses,placed)[48*160+51]; });
}
} // namespace

int main() {
    conditioning();
    passive_matching();
    peeling();
    transport();
    orientation();
    porosity();
    stress_transport();
    timings();
    std::puts("test_prep passed");
}