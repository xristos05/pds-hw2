# On Ubuntu/WSL:  sudo apt install build-essential openmpi-bin libopenmpi-dev libopenblas-dev libmatio-dev
#   (not mpich: on Ubuntu 24.04 its mpiexec starts p separate 1-process programs)
# On Aristotle:   source /mnt/apps/share/pds-data/sw/env.sh
#   make            build ./knn
#   make test       small runs, checked against a double loop
CC      = mpicc
ARCH    = -march=native
CFLAGS ?= -O3 $(ARCH) -Wall -Wextra
LDLIBS  = -lmatio -lopenblas -lm
# The starter links HDF5 by name on Aristotle; Ubuntu names it differently,
# and there matio brings it along by itself.
ifneq ($(wildcard /mnt/apps/share/pds-data/sw/env.sh),)
LDLIBS += -lhdf5
# we compile on the login node but run on others: no -march=native there
ARCH    = -mavx2 -mfma
endif

SRC = main.c kernel.c part1.c part2.c part3.c check.c ../starter/knnio.c

knn: $(SRC) knn.h ../starter/knnio.h
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDLIBS)

# odd and even p, p = 1, and n that p does not divide
test: export OMPI_MCA_rmaps_base_oversubscribe = 1
test: knn
	@set -e; for p in 1 2 3 4 5 6 8; do for n in 97 1000 4001; do \
	  for run in "1 --mode overlap" "1 --mode blocking" 2 3; do \
	    echo "== p=$$p n=$$n part $$run"; \
	    mpiexec -n $$p ./knn personal $$run -n $$n --check | grep "check: OK p=$$p "; \
	  done; done; done; echo "all tests passed"

clean:
	rm -f knn
.PHONY: test clean
