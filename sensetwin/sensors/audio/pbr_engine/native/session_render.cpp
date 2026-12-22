// One transactional numerical job, including pending receiver arrivals.
#include "session_audit.hpp"
#include "response_drive.hpp"
#include <climits>

namespace pbr::session {
namespace {

struct Shape : response::Dimensions {
    int receivers, model, delay, stats, air, parameters, width;

    explicit Shape(Source args) {
        count = integer(args.scalar(),1,1365);
        modes = integer(args.scalar(),1,4096);
        dof = integer(args.scalar(),modes+3*count,4096);
        check((dof-modes)%3 == 0);
        cavity = integer(args.scalar(),0,65536);
        poles = integer(args.scalar(),0,512);
        samples = integer(args.scalar(),1,INT_MAX);
        policy = integer(args.scalar(),0,3);
        model = integer(args.scalar(),3+5*dof,INT_MAX/2);
        delay = integer(args.scalar(),1,48000);
        stats = integer(args.scalar(),0,1)*response::diagnostic_width;
        receivers = integer(args.scalar(),1,4096);
        check(args.left == 0);
        air = count+4+2*(cavity+poles);
        parameters = 3*dof+modes*modes+7+(2+modes)*cavity+modes+5*poles;
        width = 10+count+modes;
    }

    int rows(int stride) const {
        check(samples <= INT_MAX/stride);
        return samples*stride;
    }
};

struct Output {
    double *next;
    int left;

    double *take(int size) {
        check(size <= left);
        next += size;
        left -= size;
        return next-size;
    }
};

void finite(const double *data, int length) {
    for (int i = 0; i < length; ++i) check(std::isfinite(data[i]));
}

void validate(const double *params, const Shape &s) {
    auto blade = params+3*s.dof+s.modes*s.modes;
    for (int i = 0; i < 6; ++i) check(blade[i] >= 0);
    check(blade[0] > 0);
    check(blade[1] > 0);
    check(blade[3] > 0);
    auto weights = params+s.parameters-5*s.poles;
    check(std::all_of(weights,weights+5*s.poles,
                      [](double x){ return x >= 0; }));
    for (int i = 0; i < s.poles; ++i) check(weights[2*s.poles+i] >= 1);
}

struct Block {
    Shape s;
    std::vector<double> whole;
    const double *half, *params;
    double *modal, *state, *coordinates, *totals, *energy, *frame;
    double *rows, *stats;
    Audit audit;
    const double *taps, *inputs;

    Block(Shape shape, Source in, Output out)
        : s(shape), half(in.take(s.model)), params(in.take(s.parameters)),
          modal(out.take(2*s.dof)), state(out.take(s.air)),
          coordinates(out.take(2*s.dof+s.count+3)),
          totals(out.take(4)),
          energy(out.take(8+(s.dof-s.modes)/3+s.count)),
          frame(out.take((s.delay+4)*s.receivers)),
          rows(nullptr), stats(nullptr),
          audit(in,s.dof,s.count,s.modes), taps(in.take(6*s.receivers)) {
        out.take(s.rows(s.receivers));
        for (int r = 0; r < s.receivers; ++r)
            integer(taps[6*r],1,s.delay);
        rows = out.take(s.rows(s.width));
        if (s.stats) stats = out.take(s.rows(s.stats));
        check(out.left == 0);
        auto model = in.take(s.model);
        std::copy_n(in.take(s.air),s.air,state);
        int pending = (s.delay+4)*s.receivers;
        std::copy_n(in.take(pending),pending,frame);
        inputs = in.take(s.rows(s.count+3));
        check(in.left == 0);
        validate(params,s);
        whole.assign(model,model+s.model);
        std::fill_n(frame+pending,s.rows(s.receivers),0.);
    }

    void balance(double *storage) {
        std::copy_n(whole.data()+3+3*s.dof,2*s.dof,modal);
        audit.recover(whole.data(),state,coordinates);
        auto tip = state+s.count;
        storage[0] = audit.mechanical(energy+8)
            + audit.contact(whole.data(),params,tip,s.modes);
        auto air = tip+3;
        storage[1] = dot(air,air,2*s.cavity)/2;
        auto weight = params+s.parameters-5*s.poles;
        storage[2] = exterior(s.poles,weight,air+2*s.cavity);
        storage[3] = state[s.air-1];
    }

    void filter() {
        for (int i = 0; i < s.samples; ++i) {
            double speed = rows[(i+1)*s.width-1];
            for (int r = 0; r < s.receivers; ++r)
                emit(i+int(taps[6*r]),r,speed);
        }
    }

    void emit(int start, int r, double speed) {
        for (int j = 0; j < 5; ++j)
            frame[(start+j)*s.receivers+r] += speed*taps[6*r+1+j];
    }

    int run(int32_t *error) {
        balance(energy);
        int failed = response::drive(whole.data(),half,s.model,state,
                                     params,inputs,rows,s,stats);
        if (failed) return reject(error,failed);
        balance(energy+4);
        summarize(rows,s.width,s.samples,totals);
        filter();
        return 0;
    }

    static int reject(int32_t *error, int failed) {
        if (error) *error = std::abs(failed)-1;
        return failed < 0 ? -2 : -1;
    }
};

int render(const PbrNumericJob &job, double *out) {
    try {
        Shape s({job.params,job.n_params});
        finite(job.input,job.n_input);
        Block block(s,{job.input,job.n_input},{out,job.n_output});
        return block.run(job.error_index);
    } catch (compiled::Invalid) {
        return -1;
    }
}

const NumericRegistration session{300,render};

}  // namespace
}  // namespace pbr::session
