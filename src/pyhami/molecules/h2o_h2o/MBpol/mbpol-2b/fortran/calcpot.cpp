#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

extern "C" {
    // Declare the calcpot function as C to avoid name mangling
    void calcpot_(int* n, double* vpot, const double* cart);
}

namespace py = pybind11;

// Python function that wraps the calcpot function
// double py_calcpot(py::array_t<double> cart) { 
double potential(py::array_t<double> cart) { 
    // Check that the array cart has the correct dimension
    if (cart.ndim() != 1) {
        throw std::runtime_error("The cart input must be a 1D array.");
    }

    // Read-only access to cart
    py::buffer_info cart_buf = cart.request();
    const double* cart_ptr = static_cast<const double*>(cart_buf.ptr);

    // Initialize vpot
    double vpot = 0.0;

    // Definition static value
    int n = 2;

    // Call the calcpot function
    calcpot_(&n, &vpot, cart_ptr);

    // return vpot
    return vpot;
}

// Bind the function using Pybind11 
PYBIND11_MODULE(water_dimer_MBpol_1, m) {
    m.def("potential", &potential, "Calculate the potential using calcpot");
}
