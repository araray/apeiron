/* Read the 16 MiB field notes arena created by the tutorial. */
#include <apeiron/bindings/apeiron_c.h>
#include <inttypes.h>
#include <stdio.h>
#include <sys/stat.h>

int main(int argc, char **argv) {
    struct stat st;
    if (argc != 2 || stat(argv[1], &st) != 0 || st.st_size != 16 * 1024 * 1024) {
        fprintf(stderr, "usage: search FIELDNOTES_ARENA (16 MiB)\n");
        return 2;
    }
    int rc = 1;
    aprn_arena_t *arena = aprn_arena_open(argv[1], 16, 4096, 0, 1);
    aprn_hnsw_t *index = NULL;
    const float *row = NULL;
    aprn_search_result_t hits[3];
    if (!arena || aprn_arena_embedding_dim(arena) != 8 ||
        aprn_arena_entity_count(arena) != 12) goto done;
    index = aprn_hnsw_create(arena, 8, 0, 0, 0);
    if (!index || !aprn_get_vector(arena, 0, 8, &row)) goto done;
    uint32_t count = aprn_hnsw_search(index, row, 3, hits);
    for (uint32_t i = 0; i < count; ++i)
        printf("entity=%" PRIu64 " distance=%.5f\n", hits[i].entity_id, hits[i].distance);
    rc = count == 3 ? 0 : 1;
done:
    if (rc) {
        const char *error = aprn_last_error();
        fprintf(stderr, "%s\n", error ? error : "Check the field notes arena and index");
    }
    aprn_hnsw_destroy(index);
    aprn_arena_destroy(arena);
    return rc;
}
