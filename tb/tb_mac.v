`timescale 1ns / 1ps
// =============================================================================
// tb_mac.v : self-checking testbench for mac.v (spec.md v0.1, section 7)
//
// - A 64-bit golden model applies the section 4.1 next-state table and is
//   compared against the DUT (acc modulo 2^32, valid) after EVERY clock edge.
// - Directed tests T2..T8 also check hard-coded expected values taken
//   straight from the spec, so the golden model itself is cross-checked.
// - T6 also checks mid-cycle that the reset is synchronous.
// - T1 runs N_RANDOM biased-random cycles.
// - Ends with PASS only if the error count is 0.
//
// Timing convention: inputs change on negedge clk; outputs are checked
// shortly after posedge clk. This avoids races with the DUT's flip-flops.
//
// Run:  iverilog -g2012 -o sim tb/tb_mac.v rtl/mac.v && vvp sim
// =============================================================================
module tb_mac;

  // ---------------------------------------------------------------------------
  // Parameters
  // ---------------------------------------------------------------------------
  localparam integer N_RANDOM    = 20000;   // T1 length (spec: >= 10,000)
  localparam integer SEED        = 2026;    // fixed seed -> reproducible runs
  localparam integer MAX_PRINT   = 20;      // stop printing after this many errors
  localparam integer T7_PRODUCTS = 131071;  // exact overflow-free limit (spec 5.3)

  // ---------------------------------------------------------------------------
  // DUT signals and instance
  // ---------------------------------------------------------------------------
  reg                clk;
  reg                rst_n, en, clr;
  reg  signed [7:0]  a, b;
  wire signed [31:0] acc;
  wire               valid;

  mac dut (
    .clk   (clk),
    .rst_n (rst_n),
    .en    (en),
    .clr   (clr),
    .a     (a),
    .b     (b),
    .acc   (acc),
    .valid (valid)
  );

  // ---------------------------------------------------------------------------
  // Clock: 10 ns period
  // ---------------------------------------------------------------------------
  initial clk = 1'b0;
  always #5 clk = ~clk;

  // ---------------------------------------------------------------------------
  // Waveform dump (open with: gtkwave tb_mac.vcd)
  // ---------------------------------------------------------------------------
  initial begin
    $dumpfile("tb_mac.vcd");
    $dumpvars(0, tb_mac);
  end

  // ---------------------------------------------------------------------------
  // Golden model
  // Written differently from the DUT on purpose: both operands are explicitly
  // sign-extended to 64 bits before multiplying, and the accumulator is 64 bits
  // wide, so it never overflows. The DUT must match its lower 32 bits
  // (= modulo 2^32, spec 5.4).
  // ---------------------------------------------------------------------------
  function signed [63:0] gold_mul(input signed [7:0] x, input signed [7:0] y);
    gold_mul = $signed({{56{x[7]}}, x}) * $signed({{56{y[7]}}, y});
  endfunction

  reg signed [63:0] gold_acc;
  reg               gold_valid;

  always @(posedge clk) begin
    if (!rst_n) begin                          // reset: highest priority
      gold_acc   <= 64'sd0;
      gold_valid <= 1'b0;
    end else begin
      if (clr && en)  gold_acc <= gold_mul(a, b);             // restart with first term
      else if (clr)   gold_acc <= 64'sd0;                     // clear only
      else if (en)    gold_acc <= gold_acc + gold_mul(a, b);  // accumulate
      // else: hold
      gold_valid <= en;
    end
  end

  // ---------------------------------------------------------------------------
  // Bookkeeping
  // ---------------------------------------------------------------------------
  reg     [8*8-1:0] test_name;        // current test label, for error messages
  reg               check_on;         // golden checking starts after first reset
  integer           errors;
  integer           cycles_checked;
  integer           test_start_errors;
  integer           seed;
  integer           i;

  // ---------------------------------------------------------------------------
  // Checker 1: DUT vs golden model, every cycle
  // ---------------------------------------------------------------------------
  always @(posedge clk) begin
    #1;
    if (check_on) begin
      cycles_checked = cycles_checked + 1;
      if ((acc !== gold_acc[31:0]) || (valid !== gold_valid)) begin
        errors = errors + 1;
        if (errors <= MAX_PRINT)
          $display("ERROR [%0s] t=%0t ns | in: rst_n=%b clr=%b en=%b a=%0d b=%0d | acc exp=%0d got=%0d | valid exp=%b got=%b",
                   test_name, $time, rst_n, clr, en, a, b,
                   $signed(gold_acc[31:0]), acc, gold_valid, valid);
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Tasks
  // ---------------------------------------------------------------------------

  // Apply one cycle of inputs on the falling edge. The next rising edge samples them.
  task drive(input r, input c, input e, input signed [7:0] x, input signed [7:0] y);
    begin
      @(negedge clk);
      rst_n = r; clr = c; en = e; a = x; b = y;
    end
  endtask

  // Checker 2: compare the DUT with a value hard-coded from the spec.
  // Call right after drive(): waits for the rising edge that samples those inputs.
  task expect_out(input signed [31:0] exp_acc, input exp_valid);
    begin
      @(posedge clk);
      #2;
      if ((acc !== exp_acc) || (valid !== exp_valid)) begin
        errors = errors + 1;
        if (errors <= MAX_PRINT)
          $display("ERROR [%0s] t=%0t ns | spec check | acc exp=%0d got=%0d | valid exp=%b got=%b",
                   test_name, $time, exp_acc, acc, exp_valid, valid);
      end
    end
  endtask

  // Checker 3: compare the DUT mid-cycle, 1 ns after drive(), BEFORE the next
  // rising edge. Used to prove the reset is synchronous (spec 2): asserting
  // rst_n must not change acc/valid until the clock edge.
  task expect_now(input signed [31:0] exp_acc, input exp_valid);
    begin
      #1;
      if ((acc !== exp_acc) || (valid !== exp_valid)) begin
        errors = errors + 1;
        if (errors <= MAX_PRINT)
          $display("ERROR [%0s] t=%0t ns | mid-cycle check (outputs changed before clock edge, async reset?) | acc exp=%0d got=%0d | valid exp=%b got=%b",
                   test_name, $time, exp_acc, acc, exp_valid, valid);
      end
    end
  endtask

  task start_test(input [8*8-1:0] name);
    begin
      test_name         = name;
      test_start_errors = errors;
    end
  endtask

  // Ends a test with one idle cycle so the last driven cycle is fully checked.
  task end_test;
    begin
      drive(1'b1, 1'b0, 1'b0, 8'sd0, 8'sd0);
      @(posedge clk);
      #2;
      if (errors == test_start_errors)
        $display("  %-4s pass", test_name);
      else
        $display("  %-4s FAIL (%0d errors)", test_name, errors - test_start_errors);
    end
  endtask

  // Random operand with extra weight on the corners -128, 127 and 0.
  function signed [7:0] pick_operand(input [31:0] r);
    case (r[3:0])
      4'd0:    pick_operand = 8'h80;      // -128
      4'd1:    pick_operand = 8'h7F;      //  127
      4'd2:    pick_operand = 8'h00;      //    0
      default: pick_operand = r[15:8];    // uniform random byte
    endcase
  endfunction

  // ---------------------------------------------------------------------------
  // Test sequence
  // ---------------------------------------------------------------------------
  initial begin
    errors         = 0;
    cycles_checked = 0;
    check_on       = 1'b0;
    seed           = SEED;
    test_name      = "RST";

    // Inputs are defined from time 0, with reset asserted.
    rst_n = 1'b0; clr = 1'b0; en = 1'b0; a = 8'sd0; b = 8'sd0;

    $display("tb_mac: starting (seed = %0d)", SEED);

    // ---- Initial reset ------------------------------------------------------
    start_test("RST");
    repeat (3) @(posedge clk);
    check_on = 1'b1;                       // DUT and golden model are both 0 now
    drive(1'b0, 1'b0, 1'b0, 8'sd0, 8'sd0);
    expect_out(32'sd0, 1'b0);
    end_test;

    // ---- T8: example waveform from spec 4.3 ---------------------------------
    start_test("T8");
    drive(1'b1, 1'b1, 1'b1,  8'sd1,  8'sd4);  expect_out(32'sd4,     1'b1);
    drive(1'b1, 1'b0, 1'b1,  8'sd2,  8'sd5);  expect_out(32'sd14,    1'b1);
    drive(1'b1, 1'b0, 1'b1,  8'sd3,  8'sd6);  expect_out(32'sd32,    1'b1);
    drive(1'b1, 1'b1, 1'b1, -8'sd128, -8'sd128); expect_out(32'sd16384, 1'b1);
    drive(1'b1, 1'b0, 1'b0,  8'sd0,  8'sd0);  expect_out(32'sd16384, 1'b0);
    end_test;

    // ---- T2: sign handling and the 2^14 corner ------------------------------
    start_test("T2");
    drive(1'b1, 1'b1, 1'b1, -8'sd128, -8'sd128); expect_out( 32'sd16384, 1'b1);
    drive(1'b1, 1'b1, 1'b1, -8'sd128,  8'sd127); expect_out(-32'sd16256, 1'b1);
    drive(1'b1, 1'b1, 1'b1,  8'sd127, -8'sd128); expect_out(-32'sd16256, 1'b1);
    drive(1'b1, 1'b1, 1'b1,  8'sd127,  8'sd127); expect_out( 32'sd16129, 1'b1);
    drive(1'b1, 1'b1, 1'b1,  8'sd0,   -8'sd128); expect_out( 32'sd0,     1'b1);
    drive(1'b1, 1'b1, 1'b1,  8'sd127,  8'sd0);   expect_out( 32'sd0,     1'b1);
    drive(1'b1, 1'b1, 1'b1, -8'sd1,   -8'sd1);   expect_out( 32'sd1,     1'b1);
    // Negative products through the ACCUMULATE path (the sign-extension trap)
    drive(1'b1, 1'b1, 1'b1, -8'sd1,    8'sd1);   expect_out(-32'sd1,     1'b1);
    drive(1'b1, 1'b0, 1'b1, -8'sd1,    8'sd1);   expect_out(-32'sd2,     1'b1);
    drive(1'b1, 1'b0, 1'b1, -8'sd128,  8'sd127); expect_out(-32'sd16258, 1'b1);
    drive(1'b1, 1'b0, 1'b1,  8'sd127,  8'sd127); expect_out(-32'sd129,   1'b1);
    end_test;

    // ---- T3: clr and en together = bubble-free restart ----------------------
    start_test("T3");
    drive(1'b1, 1'b1, 1'b1,  8'sd10,  8'sd10);  expect_out(32'sd100, 1'b1);
    drive(1'b1, 1'b0, 1'b1,  8'sd10,  8'sd10);  expect_out(32'sd200, 1'b1);
    drive(1'b1, 1'b1, 1'b1, -8'sd3,   8'sd7);   expect_out(-32'sd21, 1'b1); // old sum discarded
    drive(1'b1, 1'b0, 1'b1,  8'sd4,   8'sd5);   expect_out(-32'sd1,  1'b1); // continues new sum
    end_test;

    // ---- T4: clear only -----------------------------------------------------
    start_test("T4");
    drive(1'b1, 1'b1, 1'b1,  8'sd50,  8'sd50);  expect_out(32'sd2500, 1'b1);
    drive(1'b1, 1'b0, 1'b1,  8'sd50,  8'sd50);  expect_out(32'sd5000, 1'b1);
    drive(1'b1, 1'b1, 1'b0,  8'sd55,  8'sd66);  expect_out(32'sd0,    1'b0); // a, b ignored
    drive(1'b1, 1'b1, 1'b0, -8'sd128,-8'sd128); expect_out(32'sd0,    1'b0); // stays 0
    end_test;

    // ---- T5: hold (en = 0 for many cycles, inputs changing) -----------------
    start_test("T5");
    drive(1'b1, 1'b1, 1'b1, 8'sd100, 8'sd100);  expect_out(32'sd10000, 1'b1);
    for (i = 0; i < 25; i = i + 1) begin
      drive(1'b1, 1'b0, 1'b0, pick_operand($random(seed)), pick_operand($random(seed)));
      expect_out(32'sd10000, 1'b0);
    end
    end_test;

    // ---- T6: reset has priority over clr and en -----------------------------
    start_test("T6");
    drive(1'b1, 1'b1, 1'b1, 8'sd20, 8'sd30);    expect_out(32'sd600,  1'b1);
    drive(1'b1, 1'b0, 1'b1, 8'sd20, 8'sd30);    expect_out(32'sd1200, 1'b1);
    drive(1'b0, 1'b1, 1'b1, 8'sd5,  8'sd5);                                  // rst + clr + en
    expect_now(32'sd1200, 1'b1);                                             // sync: no change yet
    expect_out(32'sd0,    1'b0);                                             // cleared at the edge
    drive(1'b1, 1'b0, 1'b1, 8'sd20, 8'sd30);    expect_out(32'sd600,  1'b1);
    drive(1'b0, 1'b0, 1'b1, 8'sd5,  8'sd5);     expect_out(32'sd0,    1'b0); // rst + en
    drive(1'b1, 1'b0, 1'b1, 8'sd2,  8'sd3);     expect_out(32'sd6,    1'b1); // restarts from 0
    end_test;

    // ---- T7: exact overflow boundary ----------------------------------------
    // 131,071 x (-128 x -128) = 2^31 - 16,384 is the last safe value.
    // One more product reaches 2^31, which wraps to -2^31 (spec 5.4).
    start_test("T7");
    drive(1'b1, 1'b1, 1'b1, -8'sd128, -8'sd128);          // product #1 (with clr)
    repeat (T7_PRODUCTS - 1)
      drive(1'b1, 1'b0, 1'b1, -8'sd128, -8'sd128);        // products #2 .. #131,071
    expect_out(32'sd2147467264, 1'b1);                    // 2^31 - 16,384
    drive(1'b1, 1'b0, 1'b1, -8'sd128, -8'sd128);          // product #131,072
    expect_out(32'sh8000_0000, 1'b1);                     // wraps to -2,147,483,648
    end_test;

    // ---- T1: biased random --------------------------------------------------
    // clr rare (1/16) so long sums build up, en mostly high (7/8),
    // rare reset (1/500), operands weighted toward -128 / 127 / 0.
    start_test("T1");
    drive(1'b1, 1'b1, 1'b0, 8'sd0, 8'sd0);                // start from a cleared acc
    for (i = 0; i < N_RANDOM; i = i + 1) begin
      drive(({$random(seed)} % 500) != 0,                 // rst_n
            ({$random(seed)} % 16)  == 0,                 // clr
            ({$random(seed)} % 8)   != 0,                 // en
            pick_operand($random(seed)),                  // a
            pick_operand($random(seed)));                 // b
    end
    end_test;

    // ---- Summary ------------------------------------------------------------
    $display("------------------------------------------------");
    $display("Cycles checked against golden model : %0d", cycles_checked);
    $display("Errors                              : %0d", errors);
    if (errors == 0)
      $display("PASS");
    else
      $display("FAIL");
    $display("------------------------------------------------");
    $finish;
  end

endmodule
