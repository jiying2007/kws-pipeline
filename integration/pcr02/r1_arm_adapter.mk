# Test driver linked to existing ARM business archives. No module_install.
driver := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
archives := $(SOURCE)/libs/arm/libs/glibc/11.1.0/static
third := $(SOURCE)/libs/3rdparty
common := $(SOURCE)/modules/common
ai := $(SOURCE)/modules/ai
inc := $(ai)/wakeup_test/chenyf $(ai) $(common) $(common)/transport $(common)/thread_name \
       $(SOURCE)/include/common $(SOURCE)/include/hdi $(SOURCE)/modules/proto \
       $(addsuffix /include,$(addprefix $(third)/,spdlog fmt libzmq libabsl protobuf))
ifeq ($(strip $(CROSS)),)
$(error CROSS required)
endif
required := $(archives)/libai.a $(archives)/libcommon.a $(archives)/libproto.a \
            $(SDK)/lib/libpcr02_wake.a $(SDK)/lib/libkws_pipeline.a \
            $(STAGE)/lib/libzmq.so $(STAGE)/lib/libprotobuf-lite.so
ifneq ($(strip $(filter-out $(wildcard $(required)),$(required))),)
$(error Missing SOURCE, SDK or STAGE inputs)
endif
ifneq ($(wildcard $(STAGE)/lib/libmsc.so*),)
$(error Use a native-only stage)
endif
.PHONY: adapter
ifeq ($(SEND_PROBE),1)
adapter: send_source
.PHONY: send_source
send_source:
	cmake -Dai="$(ai)" -P "$(driver)r1_reconnect.cmake"
send_flags := -DPCR02_SEND_PROBE=1 -DPCR02_RECONNECT_STREAM=1 -I. $(driver)reconnect_test.cpp
endif
ifeq ($(CAPTURE_CUT),1)
adapter: cut_source
.PHONY: cut_source
cut_source:
	cmake -Dai="$(ai)" -DPCR02_CAPTURE_DISPATCH=$(CAPTURE_DISPATCH) -P "$(driver)r1_capture_cut.cmake"
cut_flags := -DPCR02_CAPTURE_CUT=1 -I$(driver) cut_capture.cpp
endif
ifeq ($(CAPTURE_DISPATCH),1)
ifneq ($(CAPTURE_CUT),1)
$(error CAPTURE_DISPATCH requires CAPTURE_CUT)
endif
cut_flags += -DPCR02_CAPTURE_DISPATCH=1
endif
ifeq ($(FIXED_HIT),1)
ifneq ($(WORKER_STACK),1)
$(error FIXED_HIT requires WORKER_STACK)
endif
endif
ifeq ($(WORKER_STACK),1)
ifeq ($(INPUT_TOKEN),1)
$(error WORKER_STACK conflicts with INPUT_TOKEN)
endif
adapter: stack_source
.PHONY: stack_source
stack_source:
	cmake -Dai="$(ai)" -DPCR02_FIXED_HIT=$(FIXED_HIT) -P "$(driver)r1_worker_stack.cmake"
token_flags := -I$(driver) -I$(SDK)/include stack_wakeup.cpp
endif
ifeq ($(INPUT_TOKEN),1)
adapter: token_source
.PHONY: token_source
token_source:
	cmake -Dai="$(ai)" -P "$(driver)r1_input_token.cmake"
token_flags := -DPCR02_INPUT_TOKEN=1 -I$(SDK)/include token_wakeup.cpp
endif
ifeq ($(SLOW_RETRY_FRAMES),1)
ifeq ($(strip $(SLOW_RETRY_BUILD)),)
$(error SLOW_RETRY_FRAMES=1 requires SLOW_RETRY_BUILD)
endif
endif
ifneq ($(strip $(SLOW_RETRY_BUILD)),)
slow_dir := $(SLOW_RETRY_BUILD)/CMakeFiles/r1_slow_adapter$(if $(filter 1,$(SLOW_RETRY_FRAMES)),_frames).dir
slow_flags := $(slow_dir)/r1_slow_retry.c.o $(slow_dir)/pcr02_network.c.o \
              -Wl,--wrap=pcr02_open,--wrap=pcr02_reset,--wrap=pcr02_feed,--wrap=pcr02_close,--wrap=pcr02_set_floors
endif
adapter:
	$(CROSS)g++ -std=c++17 -O2 -mcpu=cortex-a32 -mfpu=neon-vfpv4 -mfloat-abi=hard \
	  -DSPDLOG_FMT_EXTERNAL -DPCR02_NATIVE_KWS $(addprefix -I,$(inc)) \
	  -ffunction-sections -fdata-sections $(driver)native_host.cpp $(token_flags) $(cut_flags) $(send_flags) \
	  -Wl,--gc-sections,-Map,adapter.map -L$(archives) -Wl,--start-group -lai -lcommon -lproto -Wl,--end-group \
	  $(slow_flags) $(SDK)/lib/libpcr02_wake.a $(SDK)/lib/libkws_pipeline.a \
	  -L$(STAGE)/lib -Wl,-rpath-link,$(STAGE)/lib -lprotobuf-lite -lzmq -lspdlog -lfmt \
	  -Wl,--as-needed $(wildcard $(STAGE)/lib/libabsl_*.so) -pthread -lm -ldl -o adapter
