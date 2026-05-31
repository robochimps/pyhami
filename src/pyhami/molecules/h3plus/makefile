goal: potenlib

SO_EXT = so

FOR = ifx
FFLAGS = -O3 -fPIC
F77FLAGS = -O3 -fPIC
LAPACK =  -llapack -lblas
SOLIB_FLAGS = -shared

LIB = $(LAPACK)

OBJ = poten.o h3pnewpot.o potential.o

potenlib: $(OBJ)
	$(FOR) $(SOLIB_FLAGS) $(LIB) $(OBJ) -o potenlib.$(SO_EXT)

poten.o: poten.f90
	$(FOR) -c poten.f90 $(FFLAGS)

potential.o: potential.f
	$(FOR) -c potential.f $(F77FLAGS)

h3pnewpot.o: h3pnewpot.f
	$(FOR) -c h3pnewpot.f $(F77FLAGS)

clean:
	rm $(OBJ) *.mod *.so
