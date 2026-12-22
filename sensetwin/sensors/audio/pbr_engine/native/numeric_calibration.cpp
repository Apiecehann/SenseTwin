// Empirical nylon preview with four dry modes and one radiating disk.
#include "compiled_layout.hpp"
#include <Eigen/LU>
#include <complex>

namespace pbr::compiled {
namespace {
constexpr double pi = 3.141592653589793;
using Z = std::complex<double>;
using Dynamic = Eigen::Matrix4cd;

void properties(Source &in, Sink &out) {
    double radius = in.scalar();
    double density = in.scalar();
    double modulus = in.scalar();
    double area = pi*(radius*radius);
    double mass = density*area;
    double ratio = mass/in.scalar();
    double axial = modulus*area;
    double bending = axial*(radius*radius)/4;
    double gain = in.scalar()*ratio;
    double neck = 1/std::sqrt(1.2*.0016*.045);
    out.values({area, mass, ratio, axial, bending, gain, 1.03*mass,
                .001+radius, -neck, in.scalar()*ratio});
    out.write(2*pi*in.vector(4));
}

void radiation(Source &in, Sink &out) {
    Vector center = in.vector(3);
    center += in.vector(3);
    Vector displacement = center-in.vector(3);
    Vector area = in.vector(2);
    Matrix ports = in.matrix(2,4);
    out.write(center);
    out.values({displacement.norm(), .1/std::sqrt(pi)});
    out.write(area.transpose()*(-ports)/.01);
    for (int i = 0; i < 32; ++i)
        out.values({150+i*(1350./31)});
}

void opening(Source &in, Sink &out) {
    double scale = in.scalar();
    double density = in.scalar();
    double gain = in.scalar();
    double target = in.scalar();
    double initial = target*std::pow(2.,in.scalar()/1200);
    double angle = in.scalar();
    angle -= in.scalar();
    double speed = 2*scale*initial;
    double nominal = speed*speed*density+angle*gain;
    double preload = nominal*in.scalar();
    check(preload > 0);
    out.values({nominal, std::sqrt(preload/in.scalar())/(2*scale)});
}

Z impedance(Source &in, double omega) {
    double hz = omega/(2*pi);
    check(hz >= in.scalar());
    check(hz <= in.scalar());
    int n = integer(in.scalar(),1,512);
    Vector w = in.vector(n);
    Vector d = in.vector(n);
    Vector b = in.vector(n);
    Z s(0,2*pi*hz), result{};
    for (int i = 0; i < n; ++i)
        result += s/(s*s+s*d[i]+w[i]*w[i])*b[i];
    return result;
}

Dynamic stiffness(Source &in, double omega) {
    Z s(0,omega);
    Vector w = in.vector(4);
    Vector decay = in.vector(4);
    Dynamic dry = Dynamic::Zero();
    for (int i = 0; i < 4; ++i)
        dry(i,i) = w[i]*w[i]+s*(s+2*decay[i]);
    int n = integer(in.scalar(),1,65536);
    Vector modes = in.vector(n);
    Vector area = in.vector(2);
    Matrix ports = area.asDiagonal()*in.matrix(2,n);
    Matrix air = in.matrix(2,4).transpose()*ports;
    Vector factor = -omega*omega/(modes.array().square()-omega*omega);
    Vector trace = in.vector(4);
    Dynamic load = air*factor.asDiagonal()*air.transpose();
    load += s*trace*impedance(in,omega)*trace.transpose();
    return dry+load;
}

double compliance(Source &in, double omega) {
    Dynamic body = stiffness(in,omega);
    Matrix bridge = in.matrix(2,4);
    Eigen::Matrix2cd h = bridge*body.partialPivLu().solve(
        bridge.transpose().cast<Z>());
    // Dominant transverse eigenvalue of the two-axis bridge response.
    Z mean = h.trace()/2.;
    Z delta = (h(0,0)-h(1,1))/2.;
    Z root = std::sqrt(delta*delta+h(0,1)*h(1,0));
    Z a = mean+root, b = mean-root;
    return std::abs(a) >= std::abs(b) ? a.real() : b.real();
}

void compensate(Source &in, Sink &out) {
    double rate = in.scalar();
    double hz = in.scalar();
    double scale = in.scalar();
    double mass = in.scalar();
    double bending = in.scalar();
    int spans = integer(in.scalar(),2,1366);
    check(hz > 0 && hz < rate/2);
    double omega = 2*pi*hz;
    double x = pi*(.5/spans);
    double k = pi/scale*(std::sin(x)/x);
    double speed = omega/k;
    double fixed = mass*(speed*speed)-bending*(k*k);
    double extra = fixed*2*compliance(in,omega);
    out.values({fixed*(1+extra/scale)});
}

template<void (*compute)(Source &, Sink &)>
int run(const PbrNumericJob &job, double *dest) {
    try {
        check(job.n_params == 0);
        Source in{job.input,job.n_input};
        Sink out{dest,job.n_output};
        check(Eigen::Map<const Vector>(in.data,in.left).allFinite());
        compute(in,out);
        check(in.left == 0);
        check(out.left == 0);
        return 0;
    } catch (Invalid) {
        return -1;
    }
}

const NumericRegistration material{900,run<properties>};
const NumericRegistration disk{901,run<radiation>};
const NumericRegistration nominal{902,run<opening>};
const NumericRegistration preload{903,run<compensate>};
}  // namespace
}  // namespace pbr::compiled
