# Append to the isolated PCR02 gen_exe link after r1_link_map.mk.
LIBS += -Wl,--wrap=MI_IPU_CreateCHN,--wrap=MI_IPU_DestroyDevice
LIBS += -Wl,--disable-new-dtags,-rpath,/customer/kws-r1-1214/lib
