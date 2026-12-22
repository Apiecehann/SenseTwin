// Passive one-port rational fit and causal receiver filters.
#include "compiled_layout.hpp"
#include <Eigen/SVD>
#include <complex>

namespace pbr::compiled {
namespace {
constexpr double tau = 6.2831853071795864769;
using Complex = std::complex<double>;
using Spectrum = Eigen::VectorXcd;

Spectrum read(Source &in, int n) {
    Vector re = in.vector(n);
    Vector im = in.vector(n);
    return re.cast<Complex>() + Complex(0,1)*im;
}

Vector stack(const Spectrum &z, double factor) {
    Vector out(z.size()*2);
    out << z.real(), factor*z.imag();
    return out;
}

void verify(const Spectrum &target, const Spectrum &diff) {
    double floor = target.cwiseAbs().maxCoeff()*1e-6;
    auto scale = target.cwiseAbs().array().max(floor);
    check((diff.cwiseAbs().array() <= .05*scale).all());
}

Vector projected(Matrix kernel, const Vector &target) {
    Vector norm = kernel.colwise().norm();
    kernel = kernel*norm.cwiseInverse().asDiagonal();
    double top = kernel.jacobiSvd().singularValues()[0];
    Matrix adj = kernel.transpose()/(top*top);
    Vector x = Vector::Zero(kernel.cols()), y = x;
    for (int i = 0; i < 1800; ++i) {
        Vector gradient = adj*(kernel*y-target);
        Vector next = (y-gradient).cwiseMax(0.);
        y = next + i/(i+3.)*(next-x);
        x = next;
    }
    return x.cwiseQuotient(norm);
}

Spectrum response(const Vector &hz, double w, double drag) {
    Spectrum s = Complex(0,tau)*hz;
    return s.array()/(s.array().square()+s.array()*drag+w*w);
}

void fit(const Vector &hz, Source &in, Sink &out) {
    const int n = int(hz.size());
    const double lo = tau*hz[0], hi = tau*hz[n-1];
    double ratio = std::log(hi/lo);
    check(ratio < 19);
    const int k = int(32+12*ratio);
    check(k <= 256);
    Spectrum z = read(in,n);
    check(z.real().minCoeff() >= 0);
    check(z.real().maxCoeff() > 0);
    Vector w(2*k), d(2*k);
    auto logs = Vector::LinSpaced(k,std::log(lo/2),std::log(256*hi));
    w.head(k) = logs.array().exp();
    w.tail(k) = w.head(k);
    d.head(k) = .35*w.head(k);
    d.tail(k) = 2*w.tail(k);
    Matrix kernel(2*n,2*k);
    for (int j = 0; j < 2*k; ++j)
        kernel.col(j) = stack(response(hz,w[j],d[j]),.1);
    Vector weight = projected(kernel,stack(z,.1));
    Vector actual = kernel*weight;
    Spectrum diff = actual.head(n).cast<Complex>()
        + Complex(0,10)*actual.tail(n)-z;
    verify(z,diff);
    verify(z.real(),diff.real());
    out.values({double(2*k)});
    out.write(w);
    out.write(d);
    out.write(weight);
    out.write(Vector::Zero(3*(512-2*k)));
}

void receiver(const Vector &hz, Source &in, Sink &out) {
    const int n = int(hz.size());
    double delay = std::ceil(in.scalar()/343.*48000);
    check(delay >= 1 && delay <= 48000);
    Spectrum phase = Complex(0,-tau/48000)*hz;
    Spectrum target = read(in,n).array()*(-phase*delay).array().exp();
    Matrix design(2*n,4);
    for (int j = 0; j < 4; ++j) {
        Spectrum col = (phase*j).array().exp()- (phase*(j+1)).array().exp();
        design.col(j) = stack(col,1);
    }
    auto svd = design.jacobiSvd(Eigen::ComputeThinU|Eigen::ComputeThinV);
    svd.setThreshold(1e-4);
    Vector w = svd.solve(stack(target,1));
    Vector diff = design*w-stack(target,1);
    verify(target,diff.head(n).cast<Complex>()+Complex(0,1)*diff.tail(n));
    out.values({delay,w[0],w[1]-w[0],w[2]-w[1],w[3]-w[2],-w[3]});
}

int calibrate(const PbrNumericJob &job, double *dest) {
    try {
        check(job.n_params == 2);
        int n = integer(job.params[0],4,65536);
        int paths = integer(job.params[1],1,4096);
        check(job.n_output == 1537+6*paths);
        Source in{job.input,job.n_input};
        Sink out{dest,job.n_output};
        check(Eigen::Map<const Vector>(in.data,in.left).allFinite());
        Vector hz = in.vector(n);
        check(hz[0] > 0);
        check(hz[n-1] <= 2400);
        check((hz.tail(n-1).array() > hz.head(n-1).array()).all());
        fit(hz,in,out);
        for (int i = 0; i < paths; ++i) receiver(hz,in,out);
        check(in.left == 0);
        return 0;
    } catch (Invalid) {
        return -1;
    }
}

const NumericRegistration calibration{330,calibrate};
}  // namespace
}  // namespace pbr::compiled
