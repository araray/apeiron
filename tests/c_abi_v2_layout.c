/* apeiron_v2.h compiled as C (API-02): the header is valid C, and the
 * options struct has the published size and offsets on this target. On an
 * LP64 or LLP64 target with 8-byte pointers: struct_size 0, abi_major 4,
 * max_scratch_bytes 8, max_workers 16, flags 20, options_json 24 (data 24,
 * size 32), sizeof 40; aprn_v2_bytes is 16 bytes. On a 32-bit target with
 * 4-byte pointers and size_t and 8-byte aligned uint64_t, options_json is
 * at 24 and sizeof is 32. */
#include "apeiron/bindings/apeiron_v2.h"

#include <stddef.h>
#include <stdio.h>

#if UINTPTR_MAX == 0xFFFFFFFFFFFFFFFFu
_Static_assert(sizeof(aprn_v2_bytes) == 16, "aprn_v2_bytes is 16 bytes");
_Static_assert(sizeof(aprn_v2_options) == 40, "aprn_v2_options is 40 bytes");
#else
_Static_assert(sizeof(aprn_v2_bytes) == 8, "aprn_v2_bytes is 8 bytes");
_Static_assert(sizeof(aprn_v2_options) == 32, "aprn_v2_options is 32 bytes");
#endif
_Static_assert(offsetof(aprn_v2_options, struct_size) == 0, "struct_size at 0");
_Static_assert(offsetof(aprn_v2_options, abi_major) == 4, "abi_major at 4");
_Static_assert(offsetof(aprn_v2_options, max_scratch_bytes) == 8, "max_scratch_bytes at 8");
_Static_assert(offsetof(aprn_v2_options, max_workers) == 16, "max_workers at 16");
_Static_assert(offsetof(aprn_v2_options, flags) == 20, "flags at 20");
_Static_assert(offsetof(aprn_v2_options, options_json) == 24, "options_json at 24");
_Static_assert(offsetof(aprn_v2_bytes, data) == 0, "data at 0");

int main(void) {
    /* Link against the library too: a C caller resolves every symbol. */
    aprn_v2_options o = {0};
    aprn_v2_session* s = (aprn_v2_session*)1;
    aprn_v2_result* e = (aprn_v2_result*)1;
    aprn_v2_bytes path = {(const uint8_t*)"/nonexistent/arena.aprn", 23};
    aprn_v2_bytes json = {0, 0};
    int32_t st;
    o.struct_size = (uint32_t)sizeof o;
    o.abi_major = APRN_V2_ABI_MAJOR;
    st = aprn_v2_open(path, &o, &s, &e);
    if (st != APRN_V2_E_IO || s != NULL || e == NULL) {
        fprintf(stderr, "open of a missing arena: status %d\n", (int)st);
        return 1;
    }
    if (aprn_v2_result_json(e, &json) != 0 || json.size == 0 || aprn_v2_result_status(e) != APRN_V2_E_IO) {
        fprintf(stderr, "the error envelope is not readable\n");
        return 1;
    }
    aprn_v2_result_release(e);
    aprn_v2_result_release(NULL);
    aprn_v2_close(NULL);
    aprn_v2_cancel_release(aprn_v2_cancel_new());
    printf("aprn_v2 ABI %u: options %zu bytes, options_json at %zu\n", aprn_v2_abi_major(),
           sizeof(aprn_v2_options), offsetof(aprn_v2_options, options_json));
    return aprn_v2_abi_major() == APRN_V2_ABI_MAJOR ? 0 : 1;
}
