#ifndef GMRES_H
#define GMRES_H

// GMRES: risolve Ax = b con precondizionamento Jacobi
void gmres(int nrows, int* iat, int* ja, double* coef, double* b, double* x,
           int n, int max_iter, double tol, int np);

#endif // GMRES_H
