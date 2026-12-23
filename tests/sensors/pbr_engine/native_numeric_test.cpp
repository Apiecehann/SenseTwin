// Transaction and error-location checks for the numeric ABI.
#include "job_numeric.hpp"

#include <limits>
#include <stdexcept>
#include <vector>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("numeric ABI check failed");
}

int validate_input(const PbrNumericJob &job) {
    if (job.input[0] >= 0) return 0;
    if (job.error_index) *job.error_index = 0;
    return -2;
}

int solve(const PbrNumericJob &job, double *out) {
    if (job.n_params != 1) return -1;
    if (job.n_input != job.n_output) return -1;
    out[0] = job.params[0] + job.input[0];
    return validate_input(job);
}

const pbr::NumericRegistration example{99999, solve};

struct Trial {
    double param = 2, input[2] = {4, 3}, results[2] = {11, 12};
    int32_t errors[2]{}, statuses[2]{};
    PbrJob jobs[2]{};
    PbrBatchOptions options{8, PBR_JOB_ABI_VERSION};

    Trial() {
        for (int i = 0; i < 2; ++i) {
            jobs[i].kind = PBR_JOB_NUMERIC;
            jobs[i].data.numeric = {
                99999, 1, 1, 1, &param, input + i, results + i, errors + i};
        }
    }

    void run(int expected) {
        check(sdt_pbr_run_jobs(jobs, 2, &options, statuses) == expected);
        if (expected) {
            check(results[0] == 11);
            check(results[1] == 12);
        }
    }
};

void aliases() {
    Trial t;
    auto &d = t.jobs[1].data.numeric;
    d.error_index = t.errors;
    t.run(-1);
    d.error_index = reinterpret_cast<int32_t *>(t.results);
    t.run(-1);
    d.error_index = reinterpret_cast<int32_t *>(t.input);
    t.run(-1);
    d.error_index = nullptr;
    d.output = t.input;
    t.run(-1);
}

void metadata_aliases() {
    Trial t;
    auto &d = t.jobs[1].data.numeric;
    d.error_index = t.statuses;
    t.run(-1);
    check(t.statuses[0] == -1);
    d.error_index = &t.jobs[0].data.numeric.operation;
    t.run(-1);
    check(t.jobs[0].data.numeric.operation == 99999);
    d.error_index = &t.options.parallelism;
    t.run(-1);
    check(t.options.parallelism == 8);
    d.error_index = nullptr;
    auto status = reinterpret_cast<int32_t *>(t.results);
    check(sdt_pbr_run_jobs(t.jobs, 2, &t.options, status) == -1);
    check(t.results[0] == 11);
}

void invalid_layouts() {
    Trial t;
    auto &d = t.jobs[1].data.numeric;
    d.operation = 500;
    t.run(-1);
    check(t.statuses[0] == 0);
    check(t.statuses[1] == -1);
    double dims[] = {1, 1.5, 1};
    d = {503, 3, 2, 1, dims, t.input, t.results+1, nullptr};
    t.run(-1);
    d.operation = 300;
    t.run(-1);
    d.operation = 99998;
    t.run(-1);
    check(t.statuses[0] == -1);
    check(t.statuses[1] == -1);
}

void budget_trial(PbrNumericJob descriptor, size_t enough) {
    PbrJob job{};
    job.kind = PBR_JOB_NUMERIC;
    job.data.numeric = descriptor;
    double buffer[2] = {11, 12};
    double *out[] = {buffer};
    check(pbr::execute_numeric(job, out, 8) == -1);
    check(buffer[0] == 11);
    check(buffer[1] == 12);
    check(pbr::execute_numeric(job, out, enough) == 0);
}

void budgets() {
    double dims[] = {1, 1, 1}, data[] = {1, 5, 1, 1, 1};
    budget_trial({950, 3, 5, 1, dims, data, nullptr, nullptr}, 4096);
    budget_trial({951, 3, 4, 2, dims, data, nullptr, nullptr}, 4096);
    double band[] = {4, 8, 1, 0, 0, 1, 0, 0};
    budget_trial({987, 8, 1, 1, band, data, nullptr, nullptr}, 48);
}

void budget_rollback() {
    Trial t;
    auto &d = t.jobs[1].data.numeric;
    double band[] = {20000000, 20000000, 1, 0, 0, 1, 0, 0};
    d = {987, 8, 1, 1, band, t.input, t.results+1, nullptr};
    t.run(-1);
    check(t.statuses[0] == 0);
    check(t.statuses[1] == -1);
    constexpr int n = 30000;
    double dims[] = {n, n, 1};
    std::vector<double> input(5*n, 1.), output(n, 12.);
    d = {950, 3, 5*n, n, dims, input.data(), output.data(), nullptr};
    t.run(-1);
    check(t.statuses[0] == 0);
    check(t.statuses[1] == -1);
    for (double x : output) check(x == 12.);
}

void retired_operations() {
    for (int op = 900; op <= 903; ++op) {
        Trial t;
        t.jobs[1].data.numeric.operation = op;
        t.run(-1);
        // An unknown operation rejects the batch before either job runs.
        check(t.statuses[0] == -1);
        check(t.statuses[1] == -1);
    }
}

void retired_kind(int kind) {
    Trial t;
    t.jobs[1] = {};
    t.jobs[1].kind = kind;
    t.jobs[1].sample_rate = 48000;
    t.run(-1);
    check(t.statuses[1] == -1);
}

void failures() {
    Trial t;
    auto &d = t.jobs[1].data.numeric;
    t.input[1] = -1;
    t.run(-2);
    check(t.errors[1] == 0);
    check(t.statuses[0] == 0);
    t.input[1] = std::numeric_limits<double>::infinity();
    t.run(-2);
    d.n_output = 2;
    t.run(-1);
    d.n_output = -1;
    t.run(-1);
    d.n_output = 1;
    d.operation = 0;
    t.run(-1);
}
}  // namespace

int main() {
    budgets();
    budget_rollback();
    aliases();
    metadata_aliases();
    invalid_layouts();
    retired_operations();
    retired_kind(14);
    retired_kind(20);
    failures();
    Trial t;
    t.options.abi_version = 2;
    t.run(-1);
    t.options.abi_version = 3;
    t.jobs[0].data.numeric.error_index = nullptr;
    t.run(0);
    check(t.results[0] == 6);
    check(t.results[1] == 5);
}
