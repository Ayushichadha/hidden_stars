// Execute an inspection tree with no future signals, labels or precomputed logits.
#include <algorithm>
#include <cmath>
#include <cstdint>

// Each node has five integers. Negative first field encodes -(clock+1).
// Otherwise it records a round index, followed by four branch offsets.
extern "C" void dispatch(int count, const double *stream, const double *parameters,
                         const int32_t *tree, const double *bins, int32_t *out) {
    const double *bias = parameters + 7*32;
    const double *weights = bias + 32;
    const double *head = weights + 32*16;
    for (int i=0; i<count; ++i) {
        double input[7] = {};
        int completed = -1, node = 0, paid = 0, calls = 0, prediction = -1;
        while (true) {
            int op = tree[node];
            int target = op < 0 ? -op-1 : op;
            if (completed < target) {
                while (completed < target) {
                    ++completed;
                    for (int j=0; j<7; ++j)
                        input[j] += stream[42*i+7*completed+j];
                }
                double hidden[32], logits[16];
                std::copy_n(bias,32,hidden);
                std::copy_n(head,16,logits);
                for (int j=0; j<7; ++j)
                    for (int h=0; h<32; ++h)
                        hidden[h] += input[j]*parameters[j*32+h];
                for (int h=0; h<32; ++h)
                    for (int c=0; c<16; ++c)
                        logits[c] += std::max(0.,hidden[h])*weights[h*16+c];
                ++calls;
                prediction = std::max_element(logits,logits+16)-logits;
                if (op >= 0) {
                    double total = 0;
                    for (double z : logits)
                        total += std::exp(z-logits[prediction]);
                    double probability = 1/total;
                    int bin = (probability>=bins[0]) + (probability>=bins[1]) + (probability>=bins[2]);
                    paid += op>0;
                    node = tree[node+1+bin];
                }
            }
            if (op < 0) break;
        }
        out[4*i] = completed;
        out[4*i+1] = paid;
        out[4*i+2] = calls;
        out[4*i+3] = prediction;
    }
}
