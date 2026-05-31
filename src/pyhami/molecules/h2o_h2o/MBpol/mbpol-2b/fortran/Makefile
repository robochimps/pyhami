# Makefile for creating a wrapper using Pybind11 (Python and C++ only)
CXX = g++
CXXFLAGS = -O2 -fPIC -std=c++11

# Path to Python and Pybind11 headers
PYBIND11_INC = /home/quintero/.conda/envs/python312/lib/python3.12/site-packages/pybind11/include
PYTHON_INC = /home/quintero/.conda/envs/python312/include/python3.12

# Path to the C++ static library
LIBMBPOL = ../mbpol/libmbpol.a

# Name of the Python module to be generated
MODULE_NAME = water_dimer_MBpol_1

all: $(MODULE_NAME).so

$(MODULE_NAME).so: calcpot.cpp $(LIBMBPOL)
	$(CXX) $(CXXFLAGS) -I$(PYBIND11_INC) -I$(PYTHON_INC) calcpot.cpp $(LIBMBPOL) -shared -o $(MODULE_NAME).so

clean:
	rm -f *.so *.o