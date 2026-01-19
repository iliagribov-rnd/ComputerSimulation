### OpenMP-реализация

Сборка на **Polus**:

```
module load OpenMPI
export LANG=C
export LC_ALL=C
g++ -O3 -mcpu=power8 -fopenmp -std=c++11 -Wall -o main_omp main_omp.cpp
```

Постановка на вычисление на **Polus** для **числа нитей не больше 8**:

```
mpisubmit.pl -p 1 -t NT --stdout out_main_omp.txt --stderr err_main_omp.txt -w 00:20 ./main_omp N K NT L
```

Постановка на вычисление на **Polus** для **числа нитей больше 8**:

Создание файла **omp_job.lsf**:
```
#BSUB -n 3
#BSUB -W 00:20
#BSUB -o out_main_omp.txt
#BSUB -e err_main_omp.txt
#BSUB -R "span[hosts=1]"
OMP_NUM_THREADS=NT ./main_omp N K NT L
```

Запуск:

```
bsub < omp_job.lsf
```

Где вместо **NT** надо подставить число нитей.

**N**, **K**, **L** параметры исходного задания: 
- размер сетки;
- кол-во временных шагов;
- длина сетки вдоль осей.

### MPI-реализация

Сборка на **Polus**:

```
module load SpectrumMPI
export LANG=C
export LC_ALL=C
mpicxx -std=c++11 -O3 -o main_mpi main_mpi.cpp
```

Постановка на вычисление на **Polus** для **NP процессов**:

```
mpisubmit.pl -p NP -t 1 --stdout out_main_mpi.txt --stderr err_main_mpi.txt -w 00:20 ./main_mpi N K L
```

Где вместо **NP** надо подставить число процессов.

**N**, **K**, **L** параметры исходного задания: 
- размер сетки;
- кол-во временных шагов;
- длина сетки вдоль осей.

### MPI+OpenMP-реализация

Сборка на polus:

```
module load SpectrumMPI
export LANG=C
export LC_ALL=C
OMPI_CXX=g++ mpicxx -I/opt/ibm/spectrum_mpi/include -I/opt/ibm/spectrum_mpi/include -L/opt/ibm/spectrum_mpi/lib -lmpiprofilesupport -lmpi_ibm -O3 -Wall -Wextra -std=c++11 -fopenmp main_mpi_omp.cpp -o main_mpi_omp
```

Постановка на вычисление на **Polus** для **NP процессов** и **NT нитей**:

```
mpisubmit.pl -p NP -t NT --stdout out_main_mpiomp.txt --stderr err_main_mpiomp.txt -w 00:20 ./main_mpi_omp NT N K L
```

Где вместо **NP** надо подставить число процессов, вместо **NT** - число нитей.

**N**, **K**, **L** параметры исходного задания: 
- размер сетки;
- кол-во временных шагов;
- длина сетки вдоль осей.