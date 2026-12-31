/* A gpridge library that has nothing but its version, MAJOR.MINOR from the command line. */
void gpr_abi_version(int *major, int *minor)
{
    *major = MAJOR;
    *minor = MINOR;
}
