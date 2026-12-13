// Link check of Basalt's shared CUDA targets (round K0 of the Basalt port): the program does nothing; it is linked with
// every object of every ggml-basalt- target (whole archives), so the link fails, naming the symbol, if any object needs
// a part of Basalt's core or platform that the fork does not supply. See basalt/CMakeLists.txt.
int main() { return 0; }
