#include <omp.h>
#include "../include/RHF.h"
extern "C" {
#include <cint.h>
#include <cint_funcs.h>
}
#include <vector>

struct LibcintData {
    int natm;
    int nbas;
    std::vector<int> atm;
    std::vector<int> bas;
    std::vector<double> env;
};

// Converts Walter-Feng's atomic_orbital linked list into libcint's atm, bas, env arrays
LibcintData build_libcint_data(atomic_orbital *atom_HEAD) {
    LibcintData data;
    data.natm = 0;
    data.nbas = 0;
    data.env.resize(PTR_ENV_START, 0.0); // Indices 0..19 reserved by libcint

    int atom_idx = 0;
    for (atomic_orbital *atom = atom_HEAD; atom != NULL; atom = atom->NEXT) {
        // 1. Populate atm (6 ints per atom)
        int coord_ptr = data.env.size();
        data.env.push_back(atom->cartesian[0]); // Already in Bohr (converted in main.cpp)
        data.env.push_back(atom->cartesian[1]);
        data.env.push_back(atom->cartesian[2]);

        data.atm.push_back(atom->N);      // Nuclear charge Z
        data.atm.push_back(coord_ptr);    // env offset for (x, y, z)
        data.atm.push_back(1);            // Point nuclear charge model
        data.atm.push_back(0);            // Unused
        data.atm.push_back(0);            // Unused
        data.atm.push_back(0);            // Unused

        // 2. Populate bas (8 ints per contracted shell)
        // Skip duplicate m sub-levels so each shell is added once
        orbital *orb = atom->orbital_HEAD;
        while (orb != NULL) {
            int l = orb->L;
            int nprim = orb->total;
            int nctr = 1;

            int exp_ptr = data.env.size();
            for (int p = 0; p < nprim; p++) {
                data.env.push_back(orb->exponents[p]);
            }

            int coeff_ptr = data.env.size();
            for (int p = 0; p < nprim; p++) {
                double norm_coeff = orb->coefficients[p] * CINTgto_norm(l, orb->exponents[p]);
                data.env.push_back(norm_coeff);
            }

            data.bas.push_back(atom_idx);   // Atom index
            data.bas.push_back(l);          // Angular momentum L
            data.bas.push_back(nprim);      // Number of primitives
            data.bas.push_back(nctr);       // Number of contractions
            data.bas.push_back(0);          // kappa
            data.bas.push_back(exp_ptr);    // env offset for exponents
            data.bas.push_back(coeff_ptr);  // env offset for normalized coefficients
            data.bas.push_back(0);          // Unused

            data.nbas++;

            for (int m_skip = 0; m_skip < (2 * l + 1) && orb != NULL; m_skip++) {
                orb = orb->NEXT;
            }
        }
        atom_idx++;
    }
    data.natm = atom_idx;
    return data;
}

void libcint_compute_1e(const LibcintData &cint, gsl_matrix *S, gsl_matrix *T, gsl_matrix *V, gsl_matrix *H_core) {
    int shls[2];
    int max_ao = 25;
    std::vector<double> buf_s(max_ao * max_ao);
    std::vector<double> buf_t(max_ao * max_ao);
    std::vector<double> buf_v(max_ao * max_ao);

    int mu_offset = 0;
    for (int i = 0; i < cint.nbas; i++) {
        int di = CINTcgto_spheric(i, cint.bas.data());
        int nu_offset = 0;
        for (int j = 0; j < cint.nbas; j++) {
            int dj = CINTcgto_spheric(j, cint.bas.data());
            shls[0] = i;
            shls[1] = j;

            int1e_ovlp_sph(buf_s.data(), NULL, shls, (int*)cint.atm.data(), cint.natm, (int*)cint.bas.data(), cint.nbas, (double*)cint.env.data(), NULL, NULL);
            int1e_kin_sph(buf_t.data(), NULL, shls, (int*)cint.atm.data(), cint.natm, (int*)cint.bas.data(), cint.nbas, (double*)cint.env.data(), NULL, NULL);
            int1e_nuc_sph(buf_v.data(), NULL, shls, (int*)cint.atm.data(), cint.natm, (int*)cint.bas.data(), cint.nbas, (double*)cint.env.data(), NULL, NULL);

            for (int p = 0; p < di; p++) {
                for (int q = 0; q < dj; q++) {
                    int idx = q * di + p;
                    double s_val = buf_s[idx];
                    double t_val = buf_t[idx];
                    double v_val = buf_v[idx];

                    if (S) gsl_matrix_set(S, mu_offset + p, nu_offset + q, s_val);
                    if (T) gsl_matrix_set(T, mu_offset + p, nu_offset + q, t_val);
                    if (V) gsl_matrix_set(V, mu_offset + p, nu_offset + q, v_val);
                    if (H_core) gsl_matrix_set(H_core, mu_offset + p, nu_offset + q, t_val + v_val);
                }
            }
            nu_offset += dj;
        }
        mu_offset += di;
    }
}

/* void libcint_compute_2e(const LibcintData &cint, gsl_quad_tensor *dest) {
    CINTOpt *opt = NULL;
    cint2e_sph_optimizer(&opt, (int*)cint.atm.data(), cint.natm, (int*)cint.bas.data(), cint.nbas, (double*)cint.env.data());

    std::vector<int> ao_offsets(cint.nbas + 1, 0);
    for (int i = 0; i < cint.nbas; i++) {
        ao_offsets[i + 1] = ao_offsets[i] + CINTcgto_spheric(i, cint.bas.data());
    }

    int max_ao = 25;
    std::vector<double> buf(max_ao * max_ao * max_ao * max_ao);
    int shls[4];

    for (int i = 0; i < cint.nbas; i++) {
        int di = ao_offsets[i + 1] - ao_offsets[i];
        for (int j = i; j < cint.nbas; j++) { // Symmetry 1: i <= j
            int dj = ao_offsets[j + 1] - ao_offsets[j];
            int ij = i * cint.nbas + j;

            for (int k = i; k < cint.nbas; k++) { // Symmetry 3: ij <= kl
                int dk = ao_offsets[k + 1] - ao_offsets[k];
                int l_start = (k == i) ? j : k; // Ensures k <= l AND ij <= kl

                for (int l = l_start; l < cint.nbas; l++) {
                    int dl = ao_offsets[l + 1] - ao_offsets[l];
                    shls[0] = i; shls[1] = j; shls[2] = k; shls[3] = l;

                    if (cint2e_sph(buf.data(), shls, (int*)cint.atm.data(), cint.natm, (int*)cint.bas.data(), cint.nbas, (double*)cint.env.data(), opt)) {
                        for (int s = 0; s < dl; s++) {
                            int ao_l = ao_offsets[l] + s;
                            for (int r = 0; r < dk; r++) {
                                int ao_k = ao_offsets[k] + r;
                                for (int q = 0; q < dj; q++) {
                                    int ao_j = ao_offsets[j] + q;
                                    for (int p = 0; p < di; p++) {
                                        int ao_i = ao_offsets[i] + p;
                                        double val = buf[((s * dk + r) * dj + q) * di + p];

                                        // Scatter to all 8 symmetry-equivalent positions
                                        gsl_quad_tensor_set(dest, ao_i, ao_j, ao_k, ao_l, val);
                                        gsl_quad_tensor_set(dest, ao_j, ao_i, ao_k, ao_l, val);
                                        gsl_quad_tensor_set(dest, ao_i, ao_j, ao_l, ao_k, val);
                                        gsl_quad_tensor_set(dest, ao_j, ao_i, ao_l, ao_k, val);
                                        gsl_quad_tensor_set(dest, ao_k, ao_l, ao_i, ao_j, val);
                                        gsl_quad_tensor_set(dest, ao_l, ao_k, ao_i, ao_j, val);
                                        gsl_quad_tensor_set(dest, ao_k, ao_l, ao_j, ao_i, val);
                                        gsl_quad_tensor_set(dest, ao_l, ao_k, ao_j, ao_i, val);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    CINTdel_optimizer(&opt);
} */

#include <omp.h>

void libcint_compute_2e(const LibcintData &cint, gsl_quad_tensor *dest) {
    CINTOpt *opt = NULL;
    cint2e_sph_optimizer(&opt, (int*)cint.atm.data(), cint.natm, (int*)cint.bas.data(), cint.nbas, (double*)cint.env.data());

    std::vector<int> ao_offsets(cint.nbas + 1, 0);
    for (int i = 0; i < cint.nbas; i++) {
        ao_offsets[i + 1] = ao_offsets[i] + CINTcgto_spheric(i, cint.bas.data());
    }

    int max_ao = 25;

    // Parallelize across shell pairs with dynamic scheduling (handles varying s/p/d shell sizes)
    #pragma omp parallel
    {
        // Thread-private scratch buffer and shell array
        std::vector<double> buf(max_ao * max_ao * max_ao * max_ao);
        int shls[4];

        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < cint.nbas; i++) {
            int di = ao_offsets[i + 1] - ao_offsets[i];
            for (int j = i; j < cint.nbas; j++) { // Symmetry 1: i <= j
                int dj = ao_offsets[j + 1] - ao_offsets[j];

                for (int k = i; k < cint.nbas; k++) { // Symmetry 3: ij <= kl
                    int dk = ao_offsets[k + 1] - ao_offsets[k];
                    int l_start = (k == i) ? j : k; // Ensures k <= l AND ij <= kl

                    for (int l = l_start; l < cint.nbas; l++) {
                        int dl = ao_offsets[l + 1] - ao_offsets[l];
                        shls[0] = i; shls[1] = j; shls[2] = k; shls[3] = l;

                        if (cint2e_sph(buf.data(), shls, (int*)cint.atm.data(), cint.natm, (int*)cint.bas.data(), cint.nbas, (double*)cint.env.data(), opt)) {
                            for (int s = 0; s < dl; s++) {
                                int ao_l = ao_offsets[l] + s;
                                for (int r = 0; r < dk; r++) {
                                    int ao_k = ao_offsets[k] + r;
                                    for (int q = 0; q < dj; q++) {
                                        int ao_j = ao_offsets[j] + q;
                                        for (int p = 0; p < di; p++) {
                                            int ao_i = ao_offsets[i] + p;
                                            double val = buf[((s * dk + r) * dj + q) * di + p];

                                            // Scatter to all 8 symmetry-equivalent positions
                                            gsl_quad_tensor_set(dest, ao_i, ao_j, ao_k, ao_l, val);
                                            gsl_quad_tensor_set(dest, ao_j, ao_i, ao_k, ao_l, val);
                                            gsl_quad_tensor_set(dest, ao_i, ao_j, ao_l, ao_k, val);
                                            gsl_quad_tensor_set(dest, ao_j, ao_i, ao_l, ao_k, val);
                                            gsl_quad_tensor_set(dest, ao_k, ao_l, ao_i, ao_j, val);
                                            gsl_quad_tensor_set(dest, ao_l, ao_k, ao_i, ao_j, val);
                                            gsl_quad_tensor_set(dest, ao_k, ao_l, ao_j, ao_i, val);
                                            gsl_quad_tensor_set(dest, ao_l, ao_k, ao_j, ao_i, val);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    CINTdel_optimizer(&opt);
}


// calculate the Hartree-Fock energy of the system
double HF_energy(gsl_quad_tensor * v, gsl_matrix * density_matrix, gsl_matrix * h_matrix, int length)
{
    double energy_temp = 0;
    int i, j, k, l;

    for (i = 0; i < length; i++) {
        for (j = 0; j < length; j++) {
            energy_temp += gsl_matrix_get(h_matrix, i, j) * gsl_matrix_get(density_matrix, j, i);
        }
    }

    for (i = 0; i < length; i++) {
        for (j = 0; j < length; j++) {
            for (k = 0; k < length; k++) {
                for (l = 0; l < length; l++) {
                    energy_temp += gsl_quad_tensor_get(v, i, j, k, l) * gsl_matrix_get(density_matrix, j, i) * gsl_matrix_get(density_matrix, l, k);
                    energy_temp -= 0.5 * gsl_quad_tensor_get(v, i, k, j, l) * gsl_matrix_get(density_matrix, j, i) * gsl_matrix_get(density_matrix, l, k);
                }
            }
        }
    }

    return 2.0 * energy_temp;
}

// calculate the fock matrix element
double fock_matrix_element(gsl_quad_tensor * v, gsl_matrix * density_matrix, gsl_matrix * h_matrix, int i, int j, int length)
{
    double fock_matrix_temp = gsl_matrix_get(h_matrix, j, i);
    int k, l;

    for (k = 0; k < length; k++) {
        for (l = 0; l < length; l++) {
            fock_matrix_temp += 2 * gsl_quad_tensor_get(v, j, i, k, l) * gsl_matrix_get(density_matrix, l, k);
            fock_matrix_temp -= gsl_quad_tensor_get(v, j, k, i, l) * gsl_matrix_get(density_matrix, l, k);
        }
    }

    return fock_matrix_temp;
}

// obtain the fock matrix
void fock_matrix(gsl_matrix * dest, gsl_quad_tensor * v, gsl_matrix * density_matrix, gsl_matrix * h_matrix, int length)
{
    int i, j;
    for (i = 0; i < length; i++) {
        for (j = 0; j < length; j++) {
            gsl_matrix_set(dest, i, j, fock_matrix_element(v, density_matrix, h_matrix, i, j, length));
        }
    }
}

// perform initial guess of the coefficient matrix
void initial_guess(gsl_matrix * dest, gsl_matrix * core_hamiltonian, gsl_matrix * S, int length)
{
    gsl_vector * temp_vector = gsl_vector_calloc(length);
    gsl_eigen_Lowdin_diag(core_hamiltonian, S, temp_vector, dest, length);
    gsl_vector_free(temp_vector);
}

// calculate density matrix from coefficient matrix and the number of electrons
void density_matrix(gsl_matrix * dest, gsl_matrix * coef, int el_num, int length)
{
    gsl_matrix * temp1 = gsl_matrix_calloc(length, length);
    gsl_matrix * temp2 = gsl_matrix_calloc(length, length);
    gsl_vector * vector_temp = gsl_vector_calloc(length);

    for (int i = 0; i < el_num / 2; i++) {
        gsl_matrix_get_col(vector_temp, coef, i);
        gsl_matrix_set_col(temp1, i, vector_temp);
        gsl_matrix_set_row(temp2, i, vector_temp);
    }

    gsl_matrix_mul(temp1, temp2, dest, length, length, length);

    gsl_matrix_free(temp1);
    gsl_matrix_free(temp2);
    gsl_vector_free(vector_temp);
}

// perform RHF as well as printing information
int RHF_SCF_print(double * tot_energy, gsl_vector * energy, gsl_matrix * coef, orbital * HEAD, atomic_orbital * atom_HEAD, int length, int el_num, int iteration_max, double errmax, int countmax, double alpha, int mixing_type, int SCF_INITIAL_FLAG, int SCF_FOCK_FLAG, int SCF_COEF_FLAG, int FOCK_FLAG)
{
    gsl_matrix * F, * S, * D, * h_matrix, * input_coef_temp, * output_coef_temp, * diff, * diff_temp, * mixing_temp;
    gsl_matrix * T_mat, * V_mat;
    gsl_vector * coef_vector, * difference, * vector_temp1, * vector_temp2;
    gsl_quad_tensor * v;

    F = gsl_matrix_calloc(length, length);
    S = gsl_matrix_calloc(length, length);
    D = gsl_matrix_calloc(length, length);
/*Use code with caution. */
   h_matrix = gsl_matrix_calloc(length, length);
   input_coef_temp = gsl_matrix_calloc(length, length);
   output_coef_temp = gsl_matrix_calloc(length, length);
   diff = gsl_matrix_calloc(length, length);
   diff_temp = gsl_matrix_calloc(length, length);
   mixing_temp = gsl_matrix_calloc(length, length);
   T_mat = gsl_matrix_calloc(length, length);
   V_mat = gsl_matrix_calloc(length, length);
   coef_vector = gsl_vector_calloc(length);
   difference = gsl_vector_calloc(length);
   vector_temp1 = gsl_vector_calloc(length);
   vector_temp2 = gsl_vector_calloc(length);
   v = gsl_quad_tensor_calloc(length, length, length, length);
   int i, j, count = 0;
   double energy_temp = 0, energy_bk = 0;
   double beta = 0, difference_temp = 0;
   printf("Nuclear repulsions: %10.6f\n", nuclei_repulsion(atom_HEAD));
// Build libcint arrays and compute 1e integrals
   LibcintData cint_data = build_libcint_data(atom_HEAD);
   libcint_compute_1e(cint_data, S, T_mat, V_mat, h_matrix);
   initial_guess(coef, h_matrix, S, length);
   density_matrix(D, coef, el_num, length);
   if (SCF_INITIAL_FLAG == 1) {
     printf("Overlap Integrals:\n");
     gsl_matrix_printf(S, length, length, "%10.6f");
     printf("Kinetic Energy Integrals:\n");
     gsl_matrix_printf(T_mat, length, length, "%10.6f");
     printf("Nuclear Attraction Integrals:\n");
     gsl_matrix_printf(V_mat, length, length, "%10.6f");
     printf("Core Hamiltonian Matrix:\n");
     gsl_matrix_printf(h_matrix, length, length, "%10.6f");
     printf("\nCoefficient matrix:\n");
     gsl_matrix_printf(coef, length, length, "%10.4f");
     printf("Initial Density Matrix:\n");
    gsl_matrix_printf(D, length, length, "%10.6f");
}
// Compute 2e repulsion integrals using libcint
  libcint_compute_2e(cint_data, v);
  fock_matrix(F, v, D, h_matrix, length);
  energy_temp = HF_energy(v, D, h_matrix, length);
  if (SCF_INITIAL_FLAG == 0) {
     printf("Fock Matrix: \n");
     gsl_matrix_printf(F, length, length, "%10.6f");
     printf("Energy: %lf\n", energy_temp);
     }
  printf("\n");
  printf("============================= Start SCF =============================\n\n");
  for (i = 0; i < iteration_max; i++) {
    fock_matrix(F, v, D, h_matrix, length);
    gsl_eigen_Lowdin_diag(F, S, energy, coef, length);
    density_matrix(D, coef, el_num, length);
    energy_temp = HF_energy(v, D, h_matrix, length);
    if (fabs(energy_temp - energy_bk) < errmax) count++;
    else count = 0;
    if (count >= countmax) break;
      printf("iteration = %d, energy = %lf\n", i + 1, energy_temp);
    if (SCF_FOCK_FLAG == 1) {
      printf("\nFock matrix:\n");
    gsl_matrix_printf(F, length, length, "%10.4f");
    }
   if (SCF_COEF_FLAG == 1) {
     printf("\nCoefficient matrix:\n");
     gsl_matrix_printf(coef, length, length, "%10.4f");
    }
  gsl_matrix_memcpy(diff_temp, diff);
  gsl_matrix_memcpy(diff, coef);
  gsl_matrix_sub(diff, input_coef_temp);
  energy_bk = energy_temp;
  // Anderson's mixing
  if (i > 3 && mixing_type == 1) {
    for (j = 0; j < length; j++) {
     gsl_matrix_get_col(vector_temp1, diff, j);
     gsl_matrix_get_col(vector_temp2, diff_temp, j);
     difference_temp = gsl_vector_inner_product(vector_temp1, vector_temp1, length) - gsl_vector_inner_product(vector_temp1, vector_temp2, length);
     gsl_vector_sub(vector_temp2, vector_temp1);
     beta = difference_temp / gsl_vector_inner_product(vector_temp2, vector_temp2, length);
     gsl_matrix_get_col(vector_temp1, coef, j);
     gsl_vector_scale(vector_temp1, 1.0 - beta);
     gsl_matrix_get_col(vector_temp2, output_coef_temp, j);
     gsl_vector_scale(vector_temp2, beta);
     gsl_vector_add(vector_temp1, vector_temp2);
     gsl_matrix_set_col(mixing_temp, j, vector_temp1);
     gsl_matrix_get_col(vector_temp1, input_coef_temp, j);
     gsl_vector_scale(vector_temp1, 1.0 - beta);
     gsl_matrix_get_col(vector_temp2, diff_temp, j);
     gsl_vector_scale(vector_temp2, beta);
     gsl_vector_sub(vector_temp1, vector_temp2);
     gsl_matrix_get_col(vector_temp2, output_coef_temp, j);
     gsl_vector_scale(vector_temp2, beta);
     gsl_vector_add(vector_temp1, vector_temp2);
     gsl_vector_scale(vector_temp1, 1.0 - alpha);
     gsl_matrix_get_col(vector_temp2, mixing_temp, j);
     gsl_vector_scale(vector_temp2, alpha);
     gsl_vector_add(vector_temp1, vector_temp2);
     gsl_matrix_set_col(mixing_temp, j, vector_temp1);
    }
  gsl_matrix_memcpy(output_coef_temp, coef);
  gsl_matrix_memcpy(coef, mixing_temp);
}
  gsl_matrix_memcpy(input_coef_temp, coef);
}
  printf("\n===================================================================\n\n");
  if (i == iteration_max)
    printf("WARNING: SCF not converged.\n");
  else
    printf("SCF converged.\n");
    *tot_energy = energy_temp;
  if (FOCK_FLAG == 1) {
    printf("\nFock matrix:\n");
    gsl_matrix_printf(F, length, length, "%10.6f");
   }
  gsl_matrix_free(F);
  gsl_matrix_free(S);
  gsl_matrix_free(D);
  gsl_matrix_free(h_matrix);
  gsl_matrix_free(input_coef_temp);
  gsl_matrix_free(output_coef_temp);
  gsl_matrix_free(diff);
  gsl_matrix_free(diff_temp);
  gsl_matrix_free(mixing_temp);
  gsl_matrix_free(T_mat);
  gsl_matrix_free(V_mat);
  gsl_vector_free(coef_vector);
  gsl_vector_free(difference);
  gsl_vector_free(vector_temp1);
  gsl_vector_free(vector_temp2);
  gsl_quad_tensor_free(v);
  return (i == iteration_max) ? 1 : 0;
 }
// calculate the nuclei repulsion energy
 double nuclei_repulsion(atomic_orbital * atomlist_HEAD)
{
 atomic_orbital * temp1, * temp2;
 double result = 0, distance = 0;
 for (temp1 = atomlist_HEAD; temp1 != NULL; temp1 = temp1->NEXT) {
  for (temp2 = atomlist_HEAD; temp2 != NULL; temp2 = temp2->NEXT) {
   if (temp2 != temp1) {
    double dx = temp1->cartesian[0] - temp2->cartesian[0];
    double dy = temp1->cartesian[1] - temp2->cartesian[1];
    double dz = temp1->cartesian[2] - temp2->cartesian[2];
    distance = sqrt(dx * dx + dy * dy + dz * dz);
    result += (double)temp1->N * (double)temp2->N / distance;
                      }
                    }
                  }
    return result / 2.0;
   }

/*<FollowUp>
Once you paste this into `src/RHF.cpp` and add `cint` to `CMakeLists.txt`, try compiling and running `./HF -f test/H2O.in`—let me know if the compiler throws any warnings or errors!
</FollowUp>
AI responses may include mistakes. Learn more */
