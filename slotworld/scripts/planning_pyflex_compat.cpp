// The prebuilt NvFlex archives reference glibc's removed __*_finite math symbols.
// Route them to the public libm functions so that PyFleX links on current glibc.
#include <cmath>
extern "C" {
float __powf_finite(float x, float y) { return std::pow(x, y); }
double __pow_finite(double x, double y) { return std::pow(x, y); }
float __expf_finite(float x) { return std::exp(x); }
double __exp_finite(double x) { return std::exp(x); }
float __logf_finite(float x) { return std::log(x); }
double __log_finite(double x) { return std::log(x); }
float __acosf_finite(float x) { return std::acos(x); }
double __acos_finite(double x) { return std::acos(x); }
float __asinf_finite(float x) { return std::asin(x); }
double __asin_finite(double x) { return std::asin(x); }
float __atan2f_finite(float x, float y) { return std::atan2(x, y); }
double __atan2_finite(double x, double y) { return std::atan2(x, y); }
}
