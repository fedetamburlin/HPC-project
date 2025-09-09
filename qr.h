#ifndef QR_H
#define QR_H

// Decomposizione QR classica con Gram-Schmidt
// A: matrice m x n (input)
// Q_out: matrice m x n (output, base ortonormale)
// R_out: matrice n x n (output, triangolare sup.)
void QR(double** A, int m, int n, double** Q_out, double** R_out, int np);

#endif // QR_H
