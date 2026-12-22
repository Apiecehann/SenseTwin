// Endpoint storage from physical coordinates and the original mesh.
#pragma once

#include "compiled_layout.hpp"
#include "string_pick.hpp"

namespace pbr::session {
using namespace compiled;
using namespace strings;

struct Sum {
    double total{}, low{};

    void add(double value) {
        double next = total+value;
        double high = next-total;
        low += (total-(next-high))+(value-high);
        total = next;
    }

    double value() const { return total+low; }
};

inline void summarize(const double *rows, int width, int count, double *out) {
    Sum contact, tuning, heat;
    double loss = 0;
    for (int i = 0; i < count; ++i) {
        const auto entry = rows+(i+1)*width-7;
        contact.add(entry[0]);
        tuning.add(entry[1]);
        heat.add(entry[2]+entry[3]);
        loss = std::min(loss,std::min(entry[2],entry[3]));
    }
    out[0] = contact.value();
    out[1] = tuning.value();
    out[2] = heat.value();
    out[3] = loss;
}

struct Audit {
    int n, m, count, spans, size;
    const double *transform, *mass, *omega;
    struct Cable {
        int spans;
        double h, ea, preload, bend;
        const double *trace;
    };
    std::vector<Cable> wires;
    Vector q, v;

    Audit(Source &in, int dof, int count_, int modes)
        : n(dof), m(modes), count(count_), spans(count+(n-m)/3),
          size(n+count),
          transform(in.take(n*n)), mass(in.take(n)), omega(in.take(modes)),
          q(size), v(n) {
        int left = spans;
        for (int i = 0; i < count; ++i) {
            int r = integer(in.scalar(),2,left);
            wires.push_back({r,in.scalar(),in.scalar(),in.scalar(),
                             in.scalar(),in.take(3*modes)});
            left -= r;
        }
        check(left == 0);
    }

    void recover(const double *whole, const double *state, double *dest) {
        const double *scale = whole+3+2*n;
        for (int i = 0; i < n; ++i) q[i] = scale[n+i]/scale[i];
        Eigen::Map<const Matrix> u(transform,n,n);
        q.head(n) = (u*q.head(n)).eval();
        std::copy_n(state, count, q.data()+n);
        v = u*Eigen::Map<const Vector>(scale+2*n,n);
        std::copy_n(q.data(), size, dest);
        std::copy_n(v.data(), n, dest+size);
        std::copy_n(state+count, 3, dest+size+n);
    }

    Vec node(const Cable &w, int j, int start) const {
        if (j+1 < w.spans) {
            const auto p = q.data()+start+3*j;
            return Vec{p[0],p[1],p[2]};
        }
        Vec point;
        for (int j = 0; j < 3; ++j)
            point[j] = dot(w.trace+j*m,q.data(),m);
        return point;
    }

    static double transverse(Vec delta) {
        return delta[1]*delta[1]+delta[2]*delta[2];
    }

    double wire(const Cable &w, int i, int start, double *tension) const {
        Vec last{-q[n+i],0,0}, prior{};
        double energy = w.preload*q[n+i];
        for (int j = 0; j < w.spans; ++j) {
            Vec next = node(w,j,start);
            Vec delta = next-last;
            double lateral = transverse(delta)/(2*w.h);
            double extension = delta[0]+lateral;
            energy += w.preload*lateral+w.ea*extension*extension/(2*w.h);
            tension[j] = w.preload+w.ea*extension/w.h;
            check(tension[j] > 0);
            if (j) energy += w.bend*transverse(delta-prior)/2;
            prior = delta;
            last = next;
        }
        return energy;
    }

    double linear() const {
        double energy = 0;
        for (int i = 0; i < n; ++i) energy += mass[i]*v[i]*v[i]/2;
        for (int i = 0; i < m; ++i)
            energy += omega[i]*omega[i]*q[i]*q[i]/2;
        return energy;
    }

    double mechanical(double *tension) const {
        double energy = linear();
        int start = m;
        for (int i = 0; i < count; ++i) {
            energy += wire(wires[i],i,start,tension);
            start += 3*(wires[i].spans-1);
            tension += wires[i].spans;
        }
        return energy;
    }

    double contact(const double *whole, const double *params,
                   const double *tip, int modes) const {
        Vector modal(n);
        const double *scale = whole+3+2*n;
        for (int i = 0; i < n; ++i) modal[i] = scale[n+i]/scale[i];
        Vec relative;
        for (int a = 0; a < 3; ++a)
            relative[a] = dot(params+a*n,modal.data(),n)-tip[a];
        auto blade = params+3*n+modes*modes;
        double c = std::max(0., blade[0]-norm(relative));
        return blade[1]*potential(c,blade[4]);
    }

    static double potential(double c, double h) {
        if (c < h) return c*c*c/(6*h);
        return (c*c-h*c)/2+h*h/6;
    }
};

inline double exterior(int p, const double *weight, const double *x) {
    double energy = 0;
    for (int i = 0; i < p; ++i) {
        double stiffness = weight[p+i]*2/dt;
        energy += weight[i]*(stiffness*x[i]*x[i]+x[p+i]*x[p+i]);
    }
    return energy/2;
}

}  // namespace pbr::session
