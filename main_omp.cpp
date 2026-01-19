#include <cstddef>
#include <iostream>
#include <cmath>
#include <vector>
#include <iomanip>
#include <chrono>
#include <algorithm>
#include <omp.h>

using namespace std;
#define _USE_MATH_DEFINES
// const double PI = 3.14159265358979323;
const string desc_start = "---> ";
const string desc_end = " <---";
const string divider(50, '=');


class TaskSolver3D {
private:

    double Lx, Ly, Lz;
    double hx, hy, hz;
    double hx_sqr, hy_sqr, hz_sqr;
    double tau;

    int K;
    int N;
    double T;

    double a_sqr;
    double at;

    vector<double> u_prev;
    vector<double> u_curr;
    vector<double> u_next;
    vector<double> u_analytical;

    int log_step;

public:
    TaskSolver3D(double Lx_val, double Ly_val, double Lz_val, int N_val, int K_val, int log_step=10) {
        this->Lx = Lx_val;
        this->Ly = Ly_val;
        this->Lz = Lz_val;
        this->N = N_val;
        this->K = K_val;
        this->log_step = log_step;

        this->hx = this->Lx / this->N;
        this->hy = this->Ly / this->N;
        this->hz = this->Lz / this->N;
        this->hx_sqr = this->hx * this->hx;
        this->hy_sqr = this->hy * this->hy;
        this->hz_sqr = this->hz * this->hz;

        double Lx_sqr = (this->Lx*this->Lx);
        double Ly_sqr = (this->Ly*this->Ly);
        double Lz_sqr = (this->Lz*this->Lz);
        this->at = sqrt(1.0/Lx_sqr + 1.0/Ly_sqr + 4.0/Lz_sqr);
        this->a_sqr = 1.0 / (M_PI * M_PI);
        // this->T = 2.0 * M_PI / this->at;
        this->T = 1.0;

        // sustainability
        vector<double> tmp = {this->hx, this->hy, this->hz};
        double h_min = *min_element(tmp.begin(), tmp.end());
        double tau_max = h_min / (sqrt(this->a_sqr) * sqrt(3.0));
        int K_min = static_cast<int>(T / tau_max) + 1;
        if (this->K < K_min) {
            cout <<
                desc_start <<
                    "Not enough given K: " << this->K << " for sustainability" <<
                desc_end <<
            endl;
            cout <<
                desc_start <<
                    "Use new minimal K: " << K_min << " for sustainability" <<
                desc_end <<
            endl;
            this->K = K_min;
        }
        this->tau = this->T / this->K;

        // if (this->tau > tau_max * 0.95) {
        //     cout << "" << endl;
        // }

        size_t size = (N+1) * (N+1) * (N+1);
        u_prev.resize(size, 0.0);
        u_curr.resize(size, 0.0);
        u_next.resize(size, 0.0);
        u_analytical.resize(size, 0.0);

        cout << "X: 1 type boundary, Y: 1 type boundary, Z: periodic" << endl;
        cout << "Logging step: ls=" << this->log_step << endl;
        cout << "Axis lenghts: Lx=" << this->Lx << ", Ly=" << this->Ly << ", Lz=" << this->Lz << endl;
        cout << "Nodes count: N=" << this->N << " (generally " << size << ")" << endl;
        cout << "Axis steps: hx=" << this->hx << ", hy=" << this->hy << ", hz=" << this->hz << endl;
        cout << "Time length: T=" << this->T << endl;
        cout << "Time nodes count: K=" << this->K << endl;
        cout << "Time step: tau=" << this->tau << endl;
        cout << "a²=" << this->a_sqr << ", at=" << this->at << endl;
    }

    inline int idx(int i, int j, int k) const {
        return i * (N+1) * (N+1) + j * (N+1) + k;
    }

    double analytical(double x, double y, double z, double t) const {
        return sin(M_PI * x / this->Lx) *
               sin(M_PI * y / this->Ly) *
               sin(2.0 * M_PI * z / this->Lz) *
               cos(this->at * t + 2.0 * M_PI);
    }

    double phi(double x, double y, double z) const {
        return analytical(x, y, z, 0.0);
    }

    double laplacian(const vector<double>& u, int i, int j, int k) const {
        int k_prev = (k == 0) ? (this->N - 1) : (k - 1);
        int k_next = (k == (this->N - 1)) ? 0 : (k + 1);

        double lap_x = (u[idx(i-1,j,k)] - 2.0*u[idx(i,j,k)] + u[idx(i+1,j,k)]) / this->hx_sqr;
        double lap_y = (u[idx(i,j-1,k)] - 2.0*u[idx(i,j,k)] + u[idx(i,j+1,k)]) / this->hy_sqr;
        double lap_z = (u[idx(i,j,k_prev)] - 2.0*u[idx(i,j,k)] + u[idx(i,j,k_next)]) / this->hz_sqr;

        return lap_x + lap_y + lap_z;
    }

    void initialize() {
        #pragma omp parallel for collapse(3) schedule(static)
        for (int i = 1; i < this->N; i++) {
            for (int j = 1; j < this->N; j++) {
                for (int k = 0; k < this->N; k++) {
                    double x = i * this->hx;
                    double y = j * this->hy;
                    double z = k * this->hz;

                    // formula (10) from doc
                    this->u_prev[idx(i,j,k)] = phi(x, y, z);
                }
            }
        }

        this->apply_boundary_step(this->u_prev);

        #pragma omp parallel for collapse(3) schedule(static)
        for (int i = 1; i < this->N; i++) {
            for (int j = 1; j < this->N; j++) {
                for (int k = 0; k < this->N; k++) {
                    double lap_phi = this->laplacian(this->u_prev, i, j, k);

                    // formula (12) from doc
                    this->u_curr[idx(i,j,k)] =
                        this->u_prev[idx(i,j,k)] +
                        0.5 * this->a_sqr * this->tau * this->tau * lap_phi;
                }
            }
        }

        this->apply_boundary_step(this->u_curr);
    }

    void apply_boundary_step(vector<double>& u) {
        #pragma omp parallel for collapse(2) schedule(static)
        for (int j = 0; j <= this->N; j++) {
            for (int k = 0; k <= this->N; k++) {
                u[idx(0, j, k)] = 0.0;
                u[idx(N, j, k)] = 0.0;
            }
        }

        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 0; i <= this->N; i++) {
            for (int k = 0; k <= this->N; k++) {
                u[idx(i, 0, k)] = 0.0;
                u[idx(i, N, k)] = 0.0;
            }
        }

        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 0; i <= this->N; i++) {
            for (int j = 0; j <= this->N; j++) {
                u[idx(i, j, N)] = u[idx(i, j, 0)];
            }
        }
    }

    void time_step() {
        #pragma omp parallel for collapse(3) schedule(static)
        for (int i = 1; i < this->N; i++) {
            for (int j = 1; j < this->N; j++) {
                for (int k = 0; k < this->N; k++) {
                    double lap = this->laplacian(this->u_curr, i, j, k);

                    this->u_next[idx(i,j,k)] =
                        2.0 * this->u_curr[idx(i,j,k)] -
                        this->u_prev[idx(i,j,k)] +
                        this->a_sqr * this->tau * this->tau * lap;
                }
            }
        }

        this->apply_boundary_step(this->u_next);

        swap(this->u_prev, this->u_curr);
        swap(this->u_curr, this->u_next);
    }

    double compute_error(double t) {
        double max_error = 0.0;
        #pragma omp parallel for collapse(3) schedule(static) reduction(max:max_error)
        for (int i = 0; i <= this->N; i++) {
            for (int j = 0; j <= this->N; j++) {
                for (int k = 0; k <= this->N; k++) {
                    double x = i * this->hx;
                    double y = j * this->hy;
                    double z = k * this->hz;

                    double u_base = this->analytical(x, y, z, t);
                    double error = fabs(this->u_curr[idx(i,j,k)] - u_base);

                    if (error > max_error) {max_error = error;}
                }
            }
        }

        return max_error;
    }

    void solve() {
        cout << "omp threads count: " << omp_get_max_threads() << endl;
        auto start_time = chrono::high_resolution_clock::now();

        cout << desc_start << "setting initial values" << desc_end << endl;
        this->initialize();
        cout << desc_start << "start iteration process over time" << desc_end << endl;
        for (int n = 2; n < this->K; n++) {
            double t = n * this->tau;
            this->time_step();

            if (n % this->log_step == 0 || n == this->K-1) {
                double error = this->compute_error(t);
                cout <<
                    "step " << setw(5) << n << "/" << this->K <<
                    " | t = " << fixed << setprecision(4) << t <<
                    " | error = " << scientific << setprecision(6) << error << endl;
            }
        }

        auto end_time = chrono::high_resolution_clock::now();
        chrono::duration<double> elapsed_time = end_time - start_time;

        double final_error = this->compute_error((this->K-1) * this->tau);

        cout << "computation time: " << fixed << setprecision(6) << elapsed_time.count() << " seconds" << endl;
        cout << "final error: " << scientific << setprecision(6) << final_error << endl;
    }
};


int main(int argc, char* argv[]) {
    // defaults
    double Lx = 1.0, Ly = 1.0, Lz = 1.0;
    int N = 128;
    int K = 20;
    int num_threads = 2;
    int log_step = 30;

    if (argc >= 2) {
        N = atoi(argv[1]);
    }
    if (argc >= 3) {
        K = atoi(argv[2]);
    }
    if (argc >= 4) {
        num_threads = atoi(argv[3]);
    }
    if (argc >= 5) {
        double Larg = atof(argv[4]);
        Lx = Larg;
        Ly = Larg;
        Lz = Larg;
    }

    omp_set_num_threads(num_threads);

    cout << desc_start << "start initializing task" << desc_end << endl;
    TaskSolver3D solver(Lx, Ly, Lz, N, K, log_step);
    cout << desc_start << "stop initializing task" << desc_end << endl;
    cout << divider << endl;
    cout << desc_start << "start solving task" << desc_end << endl;
    solver.solve();
    cout << desc_start << "stop solving task" << desc_end << endl;

    return 0;
}


// clang++ -Xpreprocessor -fopenmp -O3 -Wall -std=c++11 \
//         -L/opt/homebrew/opt/libomp/lib \
//         -I/opt/homebrew/opt/libomp/include \
//         -lomp -o main_omp main_omp.cpp
// ./main_omp 128 100 2
