add_executable(v7_pair_contract contract.c local.c pair.c front.c)
target_compile_options(v7_pair_contract PRIVATE -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math)
target_link_libraries(v7_pair_contract PRIVATE m)
add_test(NAME v7_pair_pcm_contract COMMAND v7_pair_contract)
