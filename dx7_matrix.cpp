#include <ap_fixed.h>
#include <ap_int.h>
#include <cmath>

// Fixed-point types tailored for Artix-7 DSP48E1 slices
typedef ap_fixed<16, 2>  sample_t; // Range: -2.0 to +1.999
typedef ap_fixed<20, 4>  accum_t;  // Extra headroom for summation
typedef ap_uint<32>      phase_t;  // 32-bit NCO phase accumulator

#define LUT_BITS 10
#define LUT_SIZE (1 << LUT_BITS)   // 1024-entry Sine BRAM

// Helper: Generate Sine ROM at compile time (synthesizes to BRAM)
static void init_sine_rom(sample_t rom[LUT_SIZE]) {
    for (int i = 0; i < LUT_SIZE; i++) {
        double angle = (2.0 * M_PI * i) / LUT_SIZE;
        rom[i] = (sample_t)std::sin(angle);
    }
}

// Top-Level HLS Function: Call once per 48 kHz audio sample tick
void dx7_matrix_engine(
    const phase_t  phase_inc[6],   // Tuning words (freq * 2^32 / 48000)
    const sample_t env_amps[6],    // Current envelope levels (0.0 to 1.0)
    const sample_t mod_mtx[6][6],  // 6x6 Modulation Matrix (kMtx)
    const sample_t out_weights[6], // Carrier output mixer (kOut)
    sample_t       &audio_out      // Final mono sample to I2S/HDMI
) {
    // Map control arrays to AXI-Lite or BRAM interfaces
    #pragma HLS INTERFACE s_axilite port=phase_inc   bundle=CTRL
    #pragma HLS INTERFACE s_axilite port=env_amps    bundle=CTRL
    #pragma HLS INTERFACE s_axilite port=mod_mtx     bundle=CTRL
    #pragma HLS INTERFACE s_axilite port=out_weights bundle=CTRL
    #pragma HLS INTERFACE ap_none   port=audio_out
    #pragma HLS INTERFACE ap_ctrl_hs port=return

    // Persistent hardware registers (retain state across 48 kHz ticks)
    static phase_t  phase_acc[6] = {0, 0, 0, 0, 0, 0};
    static sample_t prev1[6]     = {0, 0, 0, 0, 0, 0};
    static sample_t prev2[6]     = {0, 0, 0, 0, 0, 0};
    static sample_t sine_rom[LUT_SIZE];
    #pragma HLS BIND_STORAGE variable=sine_rom type=rom_1p impl=bram

    // Initialize ROM during HLS C-synthesis
    static bool rom_ready = false;
    if (!rom_ready) {
        init_sine_rom(sine_rom);
        rom_ready = true;
    }

    sample_t curr_out[6];
    #pragma HLS ARRAY_PARTITION variable=curr_out complete

    // Process all 6 operators sequentially (TDM)
    OP_LOOP: for (int op = 0; op < 6; op++) {
        #pragma HLS PIPELINE II=1

        accum_t mod_sum = 0;

        // Unroll inner 6-tap MAC so all 6 sources sum in 1 cycle
        SRC_LOOP: for (int src = 0; src < 6; src++) {
            #pragma HLS UNROLL
            sample_t mod_sig;
            if (op == src) {
                // Authentic DX7 2-sample feedback averaging
                mod_sig = (prev1[src] + prev2[src]) >> 1;
            } else {
                mod_sig = prev1[src];
            }
            mod_sum += mod_sig * mod_mtx[op][src];
        }

        // Advance 32-bit NCO phase accumulator
        phase_acc[op] += phase_inc[op];

        // Convert mod_sum into 32-bit phase offset & slice top 10 bits
        phase_t phase_offset = (phase_t)(mod_sum.range(19, 0) << 12);
        phase_t total_phase  = phase_acc[op] + phase_offset;
        ap_uint<LUT_BITS> lut_idx = total_phase.range(31, 32 - LUT_BITS);

        // BRAM Sine lookup + envelope scaling
        sample_t raw_sine = sine_rom[lut_idx];
        curr_out[op] = raw_sine * env_amps[op];
    }

    // Update 2-sample feedback history & mix carrier outputs
    accum_t mix = 0;
    MIX_LOOP: for (int op = 0; op < 6; op++) {
        #pragma HLS UNROLL
        prev2[op] = prev1[op];
        prev1[op] = curr_out[op];
        mix += curr_out[op] * out_weights[op];
    }

    // Saturate/clip to 16-bit output range
    audio_out = (sample_t)mix;
}
