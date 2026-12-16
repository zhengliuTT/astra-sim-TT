/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#ifndef __COMMUNICATOR_GROUP_HH__
#define __COMMUNICATOR_GROUP_HH__

#include <assert.h>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "astra-sim/system/Common.hh"

namespace AstraSim {

class Sys;
class CollectivePlan;
class CommunicatorGroup {
  public:
    CommunicatorGroup(int comm_group_id, std::vector<int> involved_NPUs, Sys* generator);
    // For a detailed description on why we need `workload_node_id`,
    // Refer to the comment titled [operation specific custom collective].
    CollectivePlan* get_collective_plan(ComType comm_type, uint64_t workload_node_id = -1);
    int get_position_in_group();
    void set_id(int id);
    ~CommunicatorGroup();

    std::vector<int> involved_NPUs;
    int num_streams;

  private:
    int id;
    int pos_in_group;
    Sys* generator;
    // Keyed by (comm_type, node). `node` is 0 for the usual case where one plan
    // serves every collective of a type in this group, and the workload node id
    // when that node has a per-node custom algorithm, whose schedule (and, for
    // the half-ring schedules, whose message tags) is specific to it.
    std::map<std::pair<ComType, uint64_t>, CollectivePlan*> comm_plans;
};

}  // namespace AstraSim

#endif /* __COMMUNICATOR_GROUP_HH__ */
