#include "pat.h"

#define ATTENTION_OP_NAMESPACE pat_baseline_op
#define ATTENTION_USE_MULTI_STREAM 0
#define ATTENTION_MULTI_STREAM_ENV "PAT_BASELINE_MULTI_STREAM"
#include "attention_entry.inc"
