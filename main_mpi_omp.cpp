#include <cstdlib>
#include <iostream>
#include <cmath>
#include <vector>
#include <iomanip>
#include <algorithm>
#include <mpi.h>
#include <omp.h>

using namespace std;

const int ndims = 3;
const int main_rank = 0;

class TaskSolver3D {
private:
    int rank, world_size;
    MPI_Comm* vu;
    int start_x, end_x, size_x;
    int start_y, end_y, size_y;
    int start_z, end_z, size_z;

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

    vector<double> u_prev_x_src_get, u_prev_x_dst_get;
    vector<double> u_prev_y_src_get, u_prev_y_dst_get;
    vector<double> u_prev_z_src_get, u_prev_z_dst_get;

    vector<double> u_prev_x_src_send, u_prev_x_dst_send;
    vector<double> u_prev_y_src_send, u_prev_y_dst_send;
    vector<double> u_prev_z_src_send, u_prev_z_dst_send;
    vector<double> u_prev_last_z_src_get, u_prev_last_z_src_send;

    int log_step;

public:
    TaskSolver3D(
        int rank, int world_size, MPI_Comm* vu, int dims[ndims],
        double Lx_val, double Ly_val, double Lz_val,
        int N_val, int K_val,
        int log_step=10
    ) {
        this->rank = rank;
        this->world_size = world_size;
        this->vu = vu;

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
            if (this->rank == main_rank) {
                cout << "Not enough given K: " << this->K << " for sustainability" << endl;
                cout << "Use new minimal K: " << K_min << " for sustainability" << endl;
            }
            this->K = K_min;
        }
        this->tau = this->T / this->K;

        int size_x = (this->N+1) / dims[0];
        int size_y = (this->N+1) / dims[1];
        int size_z = (this->N+1) / dims[2];
        int mpi_coords[ndims];
        MPI_Cart_coords(*this->vu, this->rank, ndims, mpi_coords);

        int start_x = size_x * mpi_coords[0], end_x = size_x * (mpi_coords[0] + 1) - 1;
        int start_y = size_y * mpi_coords[1], end_y = size_y * (mpi_coords[1] + 1) - 1;
        int start_z = size_z * mpi_coords[2], end_z = size_z * (mpi_coords[2] + 1) - 1;
        if (mpi_coords[0] == dims[0] - 1) {
            end_x += (this->N+1) % dims[0];
            size_x += (this->N+1) % dims[0];
        }
        if (mpi_coords[1] == dims[1] - 1) {
            end_y += (this->N+1) % dims[1];
            size_y += (this->N+1) % dims[1];
        }
        if (mpi_coords[2] == dims[2] - 1) {
            end_z += (this->N+1) % dims[2];
            size_z += (this->N+1) % dims[2];
        }
        this->start_x = start_x;
        this->end_x = end_x;
        this->size_x = size_x;
        this->start_y = start_y;
        this->end_y = end_y;
        this->size_y = size_y;
        this->start_z = start_z;
        this->end_z = end_z;
        this->size_z = size_z;

        int size = size_x * size_y * size_z;
        (this->u_prev).resize(size, 0.0);
        (this->u_curr).resize(size, 0.0);
        (this->u_next).resize(size, 0.0);
        (this->u_analytical).resize(size, 0.0);

        u_prev_x_src_get.resize(this->size_y * this->size_z);
        u_prev_x_src_send.resize(this->size_y * this->size_z);
        u_prev_x_dst_get.resize(this->size_y * this->size_z);
        u_prev_x_dst_send.resize(this->size_y * this->size_z);

        u_prev_y_src_get.resize(this->size_x * this->size_z);
        u_prev_y_src_send.resize(this->size_x * this->size_z);
        u_prev_y_dst_get.resize(this->size_x * this->size_z);
        u_prev_y_dst_send.resize(this->size_x * this->size_z);

        u_prev_z_src_get.resize(this->size_x * this->size_y);
        u_prev_z_src_send.resize(this->size_x * this->size_y);
        u_prev_z_dst_get.resize(this->size_x * this->size_y);
        u_prev_z_dst_send.resize(this->size_x * this->size_y);
        u_prev_last_z_src_send.resize(this->size_x * this->size_y);
        u_prev_last_z_src_get.resize(this->size_x * this->size_y);

        if (this->rank == main_rank) {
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
        MPI_Barrier(*this->vu);
    }

    inline int idx(int i, int j, int k) const {
        int linear_idx =
            (i - this->start_x) * size_y * size_z +
            (j - this->start_y) * size_z +
            (k - this->start_z);
        return linear_idx;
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
        int i_prev = i - this->start_x;
        int j_prev = j - this->start_y;
        int k_prev = k - this->start_z;
        double u_x_prev = (i - 1 < this->start_x) ? u_prev_x_src_get[j_prev * this->size_z + k_prev] : u[idx(i-1, j, k)];
        double u_x_next = (i + 1 > this->end_x) ? u_prev_x_dst_get[j_prev * this->size_z + k_prev] : u[idx(i+1, j, k)];
        double u_y_prev = (j - 1 < this->start_y) ? u_prev_y_src_get[i_prev * this->size_z + k_prev] : u[idx(i, j-1, k)];
        double u_y_next = (j + 1 > this->end_y) ? u_prev_y_dst_get[i_prev * this->size_z + k_prev] : u[idx(i, j+1, k)];
        double u_z_prev = (k - 1 < this->start_z) ? u_prev_z_src_get[i_prev * this->size_y + j_prev] : u[idx(i, j, k-1)];
        double u_z_next = (k + 1 > this->end_z) ? u_prev_z_dst_get[i_prev * this->size_y + j_prev] : u[idx(i, j, k+1)];

        double lap_x = (u_x_prev - 2.0*u[idx(i,j,k)] + u_x_next) / this->hx_sqr;
        double lap_y = (u_y_prev- 2.0*u[idx(i,j,k)] + u_y_next) / this->hy_sqr;
        double lap_z = (u_z_prev - 2.0*u[idx(i,j,k)] + u_z_next) / this->hz_sqr;

        return lap_x + lap_y + lap_z;
    }

    void axis_x_exchange(vector<double>& u) {
        int j_prev, k_prev;
        #pragma omp parallel for collapse(2) schedule(static) private(j_prev,k_prev)
        for (int j = this->start_y; j <= this->end_y; j++) {
            for (int k = this->start_z; k <= this->end_z; k++) {
                j_prev = j - this->start_y;
                k_prev = k - this->start_z;
                u_prev_x_src_send[j_prev * this->size_z + k_prev] = u[idx(this->start_x, j, k)];
                u_prev_x_dst_send[j_prev * this->size_z + k_prev] = u[idx(this->end_x, j, k)];
            }
        }
        int src_rank, dst_rank;
        int msgcount = this->size_y * this->size_z;
        MPI_Status status;
        MPI_Cart_shift(*this->vu, 0, 1, &src_rank, &dst_rank);
        MPI_Sendrecv(
            u_prev_x_dst_send.data(), msgcount, MPI_DOUBLE, dst_rank, 0,
            u_prev_x_src_get.data(), msgcount, MPI_DOUBLE, src_rank, 0,
            *this->vu, &status
        );
        MPI_Sendrecv(
            u_prev_x_src_send.data(), msgcount, MPI_DOUBLE, src_rank, 0,
            u_prev_x_dst_get.data(), msgcount, MPI_DOUBLE, dst_rank, 0,
            *this->vu, &status
        );
    }

    void axis_y_exchange(vector<double>& u) {
        int i_prev, k_prev;
        #pragma omp parallel for collapse(2) schedule(static) private(i_prev,k_prev)
        for (int i = this->start_x; i <= this->end_x; i++) {
            for (int k = this->start_z; k <= this->end_z; k++) {
                i_prev = i - this->start_x;
                k_prev = k - this->start_z;
                this->u_prev_y_src_send[i_prev * this->size_z + k_prev] = u[idx(i, this->start_y, k)];
                this->u_prev_y_dst_send[i_prev * this->size_z + k_prev] = u[idx(i, this->end_y, k)];
            }
        }
        int src_rank, dst_rank;
        int msgcount = this->size_x * this->size_z;
        MPI_Status status;
        MPI_Cart_shift(*this->vu, 1, 1, &src_rank, &dst_rank);
        MPI_Sendrecv(
            u_prev_y_dst_send.data(), msgcount, MPI_DOUBLE, dst_rank, 0,
            u_prev_y_src_get.data(), msgcount, MPI_DOUBLE, src_rank, 0,
            *this->vu, &status
        );
        MPI_Sendrecv(
            u_prev_y_src_send.data(), msgcount, MPI_DOUBLE, src_rank, 0,
            u_prev_y_dst_get.data(), msgcount, MPI_DOUBLE, dst_rank, 0,
            *this->vu, &status
        );
    }

    void axis_z_exchange(vector<double>& u) {
        int i_prev, j_prev;
        #pragma omp parallel for collapse(2) schedule(static) private(i_prev,j_prev)
        for (int i = this->start_x; i <= this->end_x; i++) {
            for (int j = this->start_y; j <= this->end_y; j++) {
                i_prev = i - this->start_x;
                j_prev = j - this->start_y;
                u_prev_z_src_send[i_prev * this->size_y + j_prev] = u[idx(i, j, this->start_z)];
                if (this->end_z == this->N) {
                    u_prev_z_dst_send[i_prev * this->size_y + j_prev] = u[idx(i, j, this->end_z - 1)];
                }
                else {
                    u_prev_z_dst_send[i_prev * this->size_y + j_prev] = u[idx(i, j, this->end_z)];
                }
            }
        }
        int src_rank, dst_rank;
        int msgcount = this->size_x * this->size_y;
        MPI_Status status;
        MPI_Cart_shift(*this->vu, 2, 1, &src_rank, &dst_rank);
        MPI_Sendrecv(
            u_prev_z_dst_send.data(), msgcount, MPI_DOUBLE, dst_rank, 0,
            u_prev_z_src_get.data(), msgcount, MPI_DOUBLE, src_rank, 0,
            *this->vu, &status
        );
        MPI_Sendrecv(
            u_prev_z_src_send.data(), msgcount, MPI_DOUBLE, src_rank, 0,
            u_prev_z_dst_get.data(), msgcount, MPI_DOUBLE, dst_rank, 0,
            *this->vu, &status
        );
    }

    void axis_z_border_exchange(vector<double>& u) {
        int i_prev, j_prev;
        int src_rank, dst_rank;
        int msgcount = this->size_x * this->size_y;
        MPI_Status status;
        MPI_Cart_shift(*this->vu, 2, 1, &src_rank, &dst_rank);
        if (this->start_z == 0 || this->end_z == this->N) {
            if (this->start_z == 0){
                #pragma omp parallel for collapse(2) schedule(static) private(i_prev,j_prev)
                for (int i = this->start_x; i <= this->end_x; i++) {
                    for (int j = this->start_y; j <= this->end_y; j++) {
                        i_prev = i - this->start_x;
                        j_prev = j - this->start_y;
                        u_prev_last_z_src_send[i_prev * this->size_y + j_prev] =
                            u[idx(i, j, this->start_z)];
                    }
                }
            }
            if (this->start_z == 0 && this->end_z == this->N) {
                u_prev_last_z_src_get = u_prev_last_z_src_send;
            }
            else {
                if (this->start_z == 0) {
                    MPI_Send(u_prev_last_z_src_send.data(), msgcount, MPI_DOUBLE, src_rank, 0, *this->vu);
                }
                else {
                    MPI_Recv(u_prev_last_z_src_get.data(), msgcount, MPI_DOUBLE, dst_rank, 0, *this->vu, &status);
                }
            }
        }
    }

    void initialize() {
        #pragma omp parallel for collapse(3) schedule(static)
        for (int i = this->start_x; i <= this->end_x; i++) {
            for (int j = this->start_y; j <= this->end_y; j++) {
                for (int k = this->start_z; k <= this->end_z; k++) {
                    if (i == 0 || i == this->N) {continue;}
                    if (j == 0 || j == this->N) {continue;}
                    if (k == this->N) {continue;}
                    double x = i * this->hx;
                    double y = j * this->hy;
                    double z = k * this->hz;

                    this->u_prev[idx(i, j, k)] = phi(x, y, z);
                }
            }
        }

        this->axis_z_border_exchange(u_prev);
        this->apply_boundary_step(u_prev);

        this->axis_x_exchange(u_prev);
        this->axis_y_exchange(u_prev);
        this->axis_z_exchange(u_prev);

        #pragma omp parallel for collapse(3) schedule(static)
        for (int i = this->start_x; i <= this->end_x; i++) {
            for (int j = this->start_y; j <= this->end_y; j++) {
                for (int k = this->start_z; k <= this->end_z; k++) {
                    if (i == 0 || j == 0) {continue;}
                    double lap_phi = this->laplacian(this->u_prev, i, j, k);

                    this->u_curr[idx(i, j, k)] =
                        this->u_prev[idx(i, j, k)] +
                        0.5 * this->a_sqr * this->tau * this->tau * lap_phi;
                }
            }
        }

        this->axis_z_border_exchange(u_curr);
        this->apply_boundary_step(u_curr);
    }

    void apply_boundary_step(vector<double>& u) {
        #pragma omp parallel for collapse(2) schedule(static)
        for (int j = this->start_y; j <= this->end_y; j++) {
            for (int k = this->start_z; k <= this->end_z; k++) {
                if (this->start_x == 0) {u[idx(this->start_x, j, k)] = 0.0;}
                if (this->end_x == this->N) {u[idx(this->end_x, j, k)] = 0.0;}
            }
        }

        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = this->start_x; i <= this->end_x; i++) {
            for (int k = this->start_z; k <= this->end_z; k++) {
                if (this->start_y == 0) {u[idx(i, this->start_y, k)] = 0.0;}
                if (this->end_y == this->N) {u[idx(i, this->end_y, k)] = 0.0;}
            }
        }

        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = this->start_x; i <= this->end_x; i++) {
            for (int j = this->start_y; j <= this->end_y; j++) {
                if (this->end_z == this->N) {
                    u[idx(i, j, this->end_z)] =
                        u_prev_last_z_src_get[(i - this->start_x) * this->size_y + (j - this->start_y)];
                }
            }
        }
    }

    void time_step() {
        this->axis_x_exchange(u_curr);
        this->axis_y_exchange(u_curr);
        this->axis_z_exchange(u_curr);

        #pragma omp parallel for collapse(3) schedule(static)
        for (int i = this->start_x; i <= this->end_x; i++) {
            for (int j = this->start_y; j <= this->end_y; j++) {
                for (int k = this->start_z; k <= this->end_z; k++) {
                    double lap = this->laplacian(this->u_curr, i, j, k);

                    this->u_next[idx(i,j,k)] =
                        2.0 * this->u_curr[idx(i,j,k)] -
                        this->u_prev[idx(i,j,k)] +
                        this->a_sqr * this->tau * this->tau * lap;
                }
            }
        }

        this->axis_z_border_exchange(u_next);
        this->apply_boundary_step(u_next);

        swap(this->u_prev, this->u_curr);
        swap(this->u_curr, this->u_next);
    }

    double compute_error(double t) {
        double max_error = 0.0;
        #pragma omp parallel for collapse(3) reduction(max:max_error) schedule(static)
        for (int i = this->start_x; i <= this->end_x; i++) {
            for (int j = this->start_y; j <= this->end_y; j++) {
                for (int k = this->start_z; k <= this->end_z; k++) {
                    double x = i * this->hx;
                    double y = j * this->hy;
                    double z = k * this->hz;

                    double u_base = this->analytical(x, y, z, t);
                    double error = fabs(this->u_curr[idx(i, j, k)] - u_base);

                    if (error > max_error) {max_error = error;}
                }
            }
        }

        double final_error = -1.0;
        MPI_Reduce(
            &max_error,
            &final_error,
            1,
            MPI_DOUBLE,
            MPI_MAX,
            main_rank,
            *this->vu
        );

        return final_error;
    }

    void solve() {
        double start_time = MPI_Wtime();
        if (this->rank == main_rank) {
            cout << "setting initial values" << endl;
        }
        this->initialize();
        if (this->rank == main_rank) {
            cout << "start iteration process over time" << endl;
        }
        for (int n = 2; n < this->K; n++) {
            double t = n * this->tau;
            this->time_step();

            if (n % this->log_step == 0 || n == this->K-1) {
                double error = this->compute_error(t);
                if (this->rank == main_rank) {
                    cout <<
                        "step " << setw(5) << n << "/" << this->K <<
                        " | t = " << fixed << setprecision(4) << t <<
                        " | error = " << scientific << setprecision(6) << error << endl;
                }
            }
        }
        double end_time = MPI_Wtime();
        double elapsed_time = end_time - start_time;
        double final_time= -1.0;
        MPI_Reduce(
            &elapsed_time,
            &final_time,
            1,
            MPI_DOUBLE,
            MPI_SUM,
            main_rank,
            *this->vu
        );
        final_time /= this->world_size;

        double final_error = this->compute_error((this->K-1) * this->tau);

        if (this->rank == main_rank) {
            cout << "computation time: " << fixed << setprecision(6) << elapsed_time << " seconds" << endl;
            cout << "final error: " << scientific << setprecision(6) << final_error << endl;
        }
    }
};

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    // MPI_Init(&argc, &argv);

    // defaults
    double Lx = 1.0, Ly = 1.0, Lz = 1.0;
    int N = 128;
    int K = 20;
    int num_threads = 1;
    int log_step = 30;

    if (argc >= 2) {
        num_threads = atoi(argv[1]);
    }
    if (argc >= 3) {
        N = atoi(argv[2]);
    }
    if (argc >= 4) {
        K = atoi(argv[3]);
    }
    if (argc >= 5) {
        double Larg = atof(argv[4]);
        Lx = Larg;
        Ly = Larg;
        Lz = Larg;
    }

    int rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    if (rank == main_rank) {
        cout << "MPI threading level: " << provided << endl;
    }

    const char* omp_env = getenv("OMP_NUM_THREADS");
    if (omp_env) {
        num_threads = max(max(num_threads, atoi(omp_env)), 1);
    }
    // omp_set_dynamic(0);
    omp_set_num_threads(num_threads);
    if (rank == main_rank) {
        cout << "OMP num threads: " << omp_get_max_threads() << endl;
        cout << "MPI num processes: " << world_size << endl;
    }

    // dims create
    int dims[ndims] = {0, 0, 0};
    MPI_Dims_create(world_size, ndims, dims);
    if (rank == main_rank) {
        cout << "Next dims were suggested by MPI: " <<
            dims[0] << " " << dims[1] << " " << dims[2] <<
        endl;
    }

    // create mpi topology
    MPI_Comm vu;
    bool reorder = true;
    int period[ndims] = {0, 0, 1};
    MPI_Cart_create(MPI_COMM_WORLD, ndims, dims, period, reorder, &vu);

    int cart_rank, cart_size;
    MPI_Comm_rank(vu, &cart_rank);
    MPI_Comm_size(vu, &cart_size);

    TaskSolver3D solver(cart_rank, cart_size, &vu, dims, Lx, Ly, Lz, N, K, log_step);
    solver.solve();

    MPI_Finalize();
    return 0;
}

/*
mpic++ -std=c++11 -O3 main_mpi_omp.cpp -o main_mpi_omp \
  -Xpreprocessor -fopenmp \
  -I"$(brew --prefix libomp)/include" \
  -L"$(brew --prefix libomp)/lib" -lomp

mpirun --oversubscribe -np 4 ./main_mpi_omp 8 128 100
*/
