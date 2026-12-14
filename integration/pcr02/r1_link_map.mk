# Load after the project build/build.mk, only for gen_exe in a disposable copy.
ifneq ($(MAKECMDGOALS),gen_exe)
$(error Only gen_exe is supported)
endif
ifeq ($(filter prog_pcr02 prog_product_test prog_tool,$(EXEFILE)),)
$(error Unexpected application)
endif
ifeq ($(strip $(PCR02_KWS_SDK)),)
$(error Native SDK required)
endif
ifneq ($(abspath $(BUILD_TOP)),$(CURDIR))
$(error Run in the isolated build root)
endif
ifneq ($(wildcard $(BUILD_TOP)/.git $(BUILD_TOP)/libs/3rdparty/aiawaken),)
$(error Require isolated sources without vendor SDK)
endif
override APP_OUT := $(BUILD_TOP)/r1-link-check
ifneq ($(wildcard $(APP_OUT)/$(EXEFILE) $(APP_OUT)/$(EXEFILE).map),)
$(error Refusing to replace previous evidence)
endif
LIBS += -Wl,-Map,$(APP_OUT)/$(EXEFILE).map
