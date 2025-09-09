#ifndef UTILS_H
#define UTILS_H

#include <iostream>
#include <cmath>
#include <omp.h>
#include <cstdlib>
#include <cstring>

// Funzioni per operazioni su matrici e vettori
void matvec_csr(int nrows, int* iat, int* ja, double* coef, double* v, double* x, int np);
double dot(double* a, double* b, int n, int np);
double norm(double* v, int n, int np);
void scalarmult(double* v, double alpha, double* out, int n, int np);
void axpy(double* y, double* x, double alpha, int n, int np);

#endif // UTILS_H
