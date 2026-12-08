module mac(
    input clk, rst_n, en, clr,
    input signed [7:0] a, b,
    output reg signed [31:0] acc,
    output reg valid
);


always@(posedge clk) begin
    if(!rst_n) begin
        // reset condition
        acc <= 32'b0;
        valid <= 1'b0;
    end else if(clr&en) begin
        // start new dot product condition
        acc <= a * b;
        valid <= 1'b1;
    end else if(clr&!en) begin
        // clear condition
        acc <= 32'b0;
        valid <= 1'b0;
    end else if(en) begin
        // accumulate condition
        acc <= acc + (a * b);
        valid <= 1'b1;
    end else begin
        // hold condition
        valid <= 1'b0;
    end
end

endmodule

