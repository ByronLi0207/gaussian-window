import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import org.apache.commons.statistics.distribution.NormalDistribution;
import org.apache.commons.statistics.distribution.TruncatedNormalDistribution;

public final class CompareApache {
    private static final NormalDistribution NORMAL = NormalDistribution.of(0, 1);
    private static volatile double sink;

    record Window(double a, double b) { }
    record Result(double mean, double variance, double logMass, boolean accepted) { }

    static Result evaluate(Window input) {
        var logMass = Math.log(NORMAL.probability(input.a, input.b));
        try {
            var window = TruncatedNormalDistribution.of(0, 1, input.a, input.b);
            return new Result(window.getMean(), window.getVariance(), logMass, true);
        } catch (IllegalArgumentException exception) {
            return new Result(Double.NaN, Double.NaN, logMass, false);
        }
    }

    static void evaluateBatch(Window[] batch) {
        var total = 0.0;
        for (var window : batch) {
            var result = evaluate(window);
            if (result.accepted) {
                total += result.mean + result.variance + result.logMass;
            }
        }
        sink = total;
    }

    static double[] measure(Window[] batch, int repeat, int iterations, int warmup) {
        for (var attempt = 0; attempt < warmup; attempt++) {
            evaluateBatch(batch);
        }
        var times = new double[repeat];
        for (var index = 0; index < repeat; index++) {
            var start = System.nanoTime();
            for (var attempt = 0; attempt < iterations; attempt++) {
                evaluateBatch(batch);
            }
            times[index] = (double) (System.nanoTime() - start) / iterations;
        }
        return times;
    }

    public static void main(String[] args) throws Exception {
        System.err.println(System.getProperty("java.runtime.version"));
        var windows = new ArrayList<Window>();
        try (var input = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
            input.readLine();
            String line;
            while ((line = input.readLine()) != null) {
                var fields = line.split(",");
                windows.add(new Window(Double.parseDouble(fields[0]), Double.parseDouble(fields[1])));
            }
        }
        if (args.length == 0) {
            System.out.println("mean,variance,log_mass,status");
            for (var window : windows) {
                var result = evaluate(window);
                System.out.println(Double.toHexString(result.mean) + ","
                    + Double.toHexString(result.variance) + "," + Double.toHexString(result.logMass)
                    + "," + (result.accepted ? "ok" : "rejected"));
            }
        } else if (args[0].equals("--benchmark")) {
            var repeat = Integer.parseInt(args[1]);
            var scalar = measure(new Window[] {windows.getFirst()}, repeat, 10_000, 15_000);
            var batch = measure(windows.toArray(Window[]::new), repeat, 30, 30);
            System.out.println("scalar_ns,batch_ns");
            for (var index = 0; index < repeat; index++) {
                System.out.println(scalar[index] + "," + batch[index]);
            }
        } else {
            throw new IllegalArgumentException("Unrecognized comparison mode");
        }
    }
}
