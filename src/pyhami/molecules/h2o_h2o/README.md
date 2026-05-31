# Wrapper for Python, Fortran, and C++ Integration

This guide outlines the steps required to create a communication layer (wrapper) between Python, Fortran, and C++ to use the `calc_pot` function.

## Steps

1. **Add Compilation Flag**

   Add the following flag to the Makefile in '../mbpol' and '../fortran':

   FFLAGS = -fPIC

2. **Clean and Compile**
   
   Run the following commands to clean and recompile the files in each folder using the new flag
   
   make clean
   make

3. **Create the Wrapper**
   
   From the terminal, navigate to the MBpol/mbpol-2b/fortran folder and run:
   
   ```
   python -m numpy.f2py -c test-mbpol1.f -m water_dimer_MBpol -L../mbpol -lmbpol -lstdc++
   ```
   
   This will create the wrapper between Python, Fortran, and C++.

4. **Move the .so File**
 
   Move the generated .so file to the H2O_H2O directory
   
   ```
   bash cp water_dimer_MBpol.cpython-XXX-x86_64-linux-gnu.so  
   ```

5. **Update setup.py**

   Add the following to the setup.py located in ../pyhami to include the .so file in the package:
   
   setup(
      .
      .
      .
      package_data={
             # Include the .so file in the pyhami.H2O_H2O package
             "pyhami/H2O_H2O": ["water_dimer_MBpol.cpython-XXX-x86_64-linux-gnu.so "],
      },
      .
      . 
      .
      )
6. **Run Setup**
   
   Finally, run the setup.py script, and the wrapper will be ready for use