#include <iostream>
#include <cmath>
#include <omp.h>
#include <cstdlib>
#include <cstring>

using namespace std;

// Matrice-vettore sparso (CRS): x = A*v.
void matvec_csr(int nrows, int* iat,int* ja,double* coef,double* v, double* x, int np){
    #pragma omp parallel for num_threads(np)
    for (int i = 0; i < nrows; i++){
        x[i] = 0.0;
        for (int j = iat[i]; j < iat[i+1]; j++){
            x[i] += coef[j] * v[ja[j]];
        }
    }
}

//-------------------------------------------------------------------------------------------

// Prodotto scalare: a · b
double dot(double* a, double* b, int n, int np) {
    double result = 0.0;
    #pragma omp parallel for reduction(+:result) num_threads(np)
    for (int i = 0; i < n; ++i)
        result += a[i] * b[i];
    return result;
}

//----------------------------------------------------------------------------------------

// Norma Euclidea (L2): ||v||
double norm(double* v, int n, int np) {
    return std::sqrt(dot(v, v, n, np));
}

//----------------------------------------------------------------------------------------

// out = alpha * v
void scalarmult(double* v, double alpha, double* out, int n, int np) {
    #pragma omp parallel for num_threads(np)
    for (int i = 0; i < n; ++i)
        out[i] = alpha * v[i];
}

//-----------------------------------------------------------------------------------------

// Operazione AXPY: y = y + alpha * x
void axpy(double* y, double* x, double alpha, int n, int np) {
    #pragma omp parallel for num_threads(np)
    for (int i = 0; i < n; ++i)
        y[i] += alpha * x[i];
}
