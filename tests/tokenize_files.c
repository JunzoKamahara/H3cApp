/* The engine's token IDs for text files, one line of IDs per file, for
 * comparison with transformers' (tools/qwen35_phase0/tokens_check.py). Not
 * in `make test`.
 *
 *   h3_tokenize <tokenizer.json> <file> [<file> ...]  */
#include "h3_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <tokenizer.json> <file>...\n", argv[0]);
        return 2;
    }
    char error[512] = "";
    h3_tokenizer *tokenizer = h3_tokenizer_load(argv[1], error, sizeof(error));
    if (!tokenizer) {
        fprintf(stderr, "tokenizer: %s\n", error);
        return 1;
    }
    for (int index = 2; index < argc; index++) {
        FILE *file = fopen(argv[index], "rb");
        if (!file) {
            fprintf(stderr, "cannot read %s\n", argv[index]);
            return 1;
        }
        fseek(file, 0, SEEK_END);
        long size = ftell(file);
        fseek(file, 0, SEEK_SET);
        char *text = malloc((size_t)size + 1);
        if (!text || fread(text, 1, (size_t)size, file) != (size_t)size) {
            fprintf(stderr, "cannot read %s\n", argv[index]);
            return 1;
        }
        text[size] = '\0';
        fclose(file);
        uint32_t *ids = NULL;
        size_t count = 0;
        if (!h3_tokenizer_encode(tokenizer, text, 0, &ids, &count, error,
                                 sizeof(error))) {
            fprintf(stderr, "%s: %s\n", argv[index], error);
            return 1;
        }
        printf("%s", argv[index]);
        for (size_t at = 0; at < count; at++) printf(" %u", ids[at]);
        printf("\n");
        h3_tokenizer_ids_free(ids);
        free(text);
    }
    h3_tokenizer_free(tokenizer);
    return 0;
}
