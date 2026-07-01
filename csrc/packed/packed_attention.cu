#include "packed.h"

#define ATTENTION_OP_NAMESPACE packed_attention_op
#define ATTENTION_USE_MULTI_STREAM 1
#define ATTENTION_MULTI_STREAM_ENV "PACKED_ATTENTION_MULTI_STREAM"
#include "attention_entry.inc"
