set -eu
gcc -O3 -fPIC -shared -ffp-contract=off kernel.c -o kernel.so
