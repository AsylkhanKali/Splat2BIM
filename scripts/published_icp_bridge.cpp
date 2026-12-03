// Thin adapter around the authors' unchanged Fast-Robust-ICP / Sparse ICP code.
// Compile against the pinned upstream checkout recorded in the run protocol.
// Inputs are metric, already approximately aligned, row-major N x 3 arrays.
#include <omp.h>
#include "FRICP.h"

extern "C" int published_icp(const double* source, int ns, const double* target,
    const double* target_normals, int nt, int method, double* output, double* info) {
    try {
        using Points = Eigen::Matrix<double, 3, Eigen::Dynamic>;
        Points X = Eigen::Map<const Points>(source, 3, ns);
        Points Y = Eigen::Map<const Points>(target, 3, nt);
        Points N = Eigen::Map<const Points>(target_normals, 3, nt);
        Points NX = Points::Zero(3, ns);
        // A shared origin preserves the supplied alignment. Independent centering
        // would silently replace our archived initialization on partial overlap.
        Eigen::Vector3d center = X.rowwise().mean();
        double scale = std::max((X.rowwise().maxCoeff()-X.rowwise().minCoeff()).norm(),
                               (Y.rowwise().maxCoeff()-Y.rowwise().minCoeff()).norm());
        if (!(scale > 0)) return 2;
        X.colwise() -= center; Y.colwise() -= center; X /= scale; Y /= scale;
        Eigen::Vector3d zero_s = Eigen::Vector3d::Zero(), zero_t = Eigen::Vector3d::Zero();
        Eigen::Matrix4d T;
        double start = omp_get_wtime();
        if (method == 3 || method == 5) {
            ICP::Parameters p;
            p.f = ICP::WELSCH; p.use_AA = true; p.max_icp = 200; p.stop = 1e-8;
            FRICP<3> solver;
            if (method == 3) solver.point_to_point(X, Y, zero_s, zero_t, p);
            else {
                p.nu_end_k = 1.0/6.0;
                solver.point_to_plane_GN(X, Y, NX, N, zero_s, zero_t, p);
            }
            T = p.res_trans; info[0] = p.convergence_iter;
        } else if (method == 6 || method == 7) {
            SICP::Parameters p;
            p.p = .4; p.max_icp = 200; p.max_outer = 100; p.max_inner = 1; p.stop = 1e-8;
            if (method == 6) SICP::point_to_point(X, Y, zero_s, zero_t, p);
            else SICP::point_to_plane(X, Y, N, zero_s, zero_t, p);
            T = p.res_trans; info[0] = p.convergence_iter;
        } else return 3;
        T.block<3,1>(0,3) = scale*T.block<3,1>(0,3)+center-T.block<3,3>(0,0)*center;
        if (!T.allFinite()) return 4;
        Eigen::Map<Eigen::Matrix<double,4,4,Eigen::RowMajor>> result(output);
        result = T;
        info[1] = omp_get_wtime()-start; info[2] = scale;
        return 0;
    } catch (...) { return 1; }
}
