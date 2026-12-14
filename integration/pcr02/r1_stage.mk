# Optional isolated research overlay. Read AFTER the PCR02 build/build.mk.
# Only run module_install for pcr02 with a fresh IMAGE_PATH.
ifeq ($(strip $(PCR02_KWS_SDK)),)
$(error An independent R1 SDK is required)
endif
ifneq ($(MODULE_PATH):$(APP_MODULE):$(EXEFILE),pcr02:1:prog_pcr02)
$(error Expected the PCR02 application module)
endif
ifneq ($(abspath $(IMAGE_PATH)),$(abspath $(BUILD_TOP))/stage-r1)
$(error Use a disposable build copy and its stage-r1 directory)
endif
ifneq ($(wildcard $(IMAGE_PATH)),)
$(error Research staging requires an absent stage-r1 directory)
endif

r1_audio := libs/3rdparty/audio/lib
r1_anl := $(strip $(R1_ANL))
ifneq ($(notdir $(r1_anl)),libanl.so.1)
$(error Set R1_ANL to the ARM compiler's -print-file-name=libanl.so.1 output)
endif
r1_dynamic := $(OUT_LIB_PATH)/$(ARCH)/libs/$(TOOLCHAIN)/$(TOOLCHAIN_VERSION)/dynamic
r1_links := $(addprefix $(r1_audio)/,libfftw3.so.3 libportaudio.so.2 libsndfile.so.1) $(r1_anl)
MODULE_REL_LIB := $(filter-out libs/3rdparty/aispeech/lib/libaispeech.so,$(MODULE_REL_LIB))
MODULE_REL_LIB += $(r1_dynamic)/libaispeech.so libs/3rdparty/agora_sdk/lib/arm/libagora-rtc-sdk.so
MODULE_REL_LIB += $(r1_audio)/libsvm.so.3 $(r1_links) $(realpath $(r1_links))

# Catch absent sources before any copy. A shell loop of cp commands alone
# can return success after an earlier command failed.
r1_missing := $(foreach f,$(MODULE_REL_LIB) $(MODULE_REL_BIN),$(if $(realpath $(f)),,$(f)))
ifneq ($(strip $(r1_missing)),)
$(error Missing staged inputs: $(r1_missing))
endif
