/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#ifndef __ROOFLINE_HH__
#define __ROOFLINE_HH__

namespace AstraSim {

class Roofline {
  public:
    Roofline(double peak_perf);
    Roofline(double bandwidth, double peak_perf);
    void set_bandwidth(double bandwidth);
    // `utilization` scales the compute ceiling for THIS op. peak_perf stays the
    // hardware constant, so a SKU projection moves peak_perf while the measured
    // achievable fraction is supplied per call.
    double get_perf(double operational_intensity, double utilization = 1.0);
    double get_peak_perf() const;

  private:
    double bandwidth;
    double peak_perf;
};

}  // namespace AstraSim

#endif /* __ROOFLINE_HH__ */
