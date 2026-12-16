#pragma once

#include <cstdint>
#include <memory>
#include <map>
#include <vector>
#include <ios>
#include <iostream>
#include <fstream>

#include "HTSimSessionImpl.hh"

#include "config.h"
#include "clock.h"
#include "mtcp.h"
#include "loggers.h"
#include "fat_tree_topology.h"
#include "topology.h"
#include "torus_topology.h"

namespace HTSim {

class HTSimProtoTcp final : public HTSimSession::HTSimSessionImpl {
    public:
        HTSimProtoTcp(const HTSim::tm_info* const tm, int argc, char** argv);
        void run(const HTSim::tm_info* const tm);
        void stop_simulation();
        void finish();
        void send_flow(HTSim::FlowInfo flow,
                       int flow_id,
                       void (*msg_handler)(void* fun_arg),
                       void* fun_arg);
        void schedule_htsim_event(HTSim::FlowInfo flow, int flow_id);

    private:
        std::unique_ptr<Clock> c;
        linkspeed_bps linkspeed;
        static const uint32_t RTT = 10; // this is per link delay; identical RTT microseconds = 0.001 ms
        static const uint32_t DEFAULT_NODES = 16;
        int algo = COUPLED_EPSILON;
        double epsilon = 1;
        uint32_t no_of_conns = 0, no_of_nodes = DEFAULT_NODES;
        std::stringstream filename;
        uint32_t tot_subs = 0;
        uint32_t cnt_con = 0;

        TcpSrc* tcpSrc;
        TcpSink* tcpSnk;
        Route* routeout, *routein;
        double extrastarttime;
        MultipathTcpSrc* mtcp;
        std::map<uint32_t, std::vector<uint32_t>*>::iterator it;
        uint32_t connID = 0;

        std::unique_ptr<TcpSinkLoggerSampling> sinkLogger;
        std::unique_ptr<TcpRtxTimerScanner> tcpRtxScanner;
        std::unique_ptr<QueueLoggerFactory> qlf;
        std::unique_ptr<Logfile> logfile;

        vector<const Route*>*** net_paths;
        int* is_dest;

        char* topo_file = NULL;

        // Optional native torus/mesh model (source-routed) for e.g. TP32.
        // Enabled with "-torus d0,d1,...". When set, packet transport uses a
        // direct-connect k-ary n-torus instead of a FatTree, so ring/2D
        // all-reduce traffic maps to nearest-neighbour links with no shared
        // spine bottleneck.
        std::string torus_dims_str;
        double torus_linkspeed_gbps = 448.0;  // Ethernet K1 = 56 GB/s
        double torus_latency_ns = 470.0;
        double torus_qsize_pkts = 2000.0;
        // "-torus_fc_group G": aligned blocks of G ranks are fully connected.
        uint32_t torus_fc_group = 0;
        std::unique_ptr<TorusTopology> torus_top;
        // "-group_chain G": K_G groups in a chain; "-group_ring G" closes it.
        uint32_t group_chain = 0;
        bool group_wrap = false;
        bool bh_k4_constrained = false;
        // Non-zero segments a group ring into per-Galaxy rings and chains the
        // Galaxies through Q(last)->Q0 links.
        uint32_t groups_per_galaxy = 0;
        bool group_balance_ties = false;
        bool group_galaxy_a2a = false;
        uint32_t group_galaxy_a2a_shift = 0;
        // Non-zero swaps the Galaxy chain for per-SiP chassis links on the
        // side positions (default: even positions), whose ring links then
        // run at the side rates.
        double group_chassis_linkspeed_gbps = 0.0;
        uint32_t group_side_mask = 0;
        double group_side_inter_linkspeed_gbps = 0.0;
        double group_side_inter_alt_linkspeed_gbps = 0.0;
        // Zero means inherit -torus_linkspeed_gbps. These allow unequal
        // intra-group and inter-group rates under a fixed per-node budget.
        double group_intra_linkspeed_gbps = 0.0;
        double group_inter_linkspeed_gbps = 0.0;
        // Optional speed for odd-numbered inter-group boundaries. With an even
        // group ring this gives every group one primary and one alternate link.
        double group_inter_alt_linkspeed_gbps = 0.0;
        std::string link_pcap_path;
        uint64_t link_pcap_packets = 0;
        std::unique_ptr<GroupChainTopology> chain_top;
        // "-tray_grid R,C,T": R x C trays of K_T, trays fully connected per
        // grid row and column (TrayGridTopology).
        std::string tray_grid_str;
        std::string tray_grid_owners;
        double tray_grid_port_gbps = 0.0;
        std::unique_ptr<TrayGridTopology> tray_top;
        // "-link_file F [-route_file R]": fabric and routes from files.
        std::string link_file;
        std::string route_file;
        std::unique_ptr<ExplicitTopology> explicit_top;
        // "-inter_tray_latency_ns L [-inter_tray_size T]": links between
        // different blocks of T consecutive ranks use L instead of the hop latency.
        double inter_tray_latency_ns = 0.0;
        uint32_t inter_tray_size = 6;

        // Base pointer to whichever topology is active (FatTree or torus).
        Topology* active_top = nullptr;

        #ifdef FAT_TREE
        std::unique_ptr<FatTreeTopology> top;
        #endif

        #ifdef OV_FAT_TREE
        std::unique_ptr<OversubscribedFatTreeTopology> top;
        #endif

        #ifdef MH_FAT_TREE
        std::unique_ptr<MultihomedFatTreeTopology> top;
        #endif

        #ifdef STAR
        std::unique_ptr<StarTopology> top;
        #endif

        #ifdef BCUBE
        std::unique_ptr<BCubeTopology> top;
        #endif

        #ifdef VL2
        std::unique_ptr<VL2Topology> top;
        #endif

};

} // namespace HTSim
