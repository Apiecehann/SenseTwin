using System;
using System.Globalization;
using System.Reflection;

// Minimal seeded CLI compiled with the pinned upstream Core sources.
internal class SeededImpact
{
    public static void Main()
    {
        string[] args = Environment.GetCommandLineArgs();
        if (args.Length != 8)
            throw new ArgumentException("Expected: primary secondary speed mass seed rate gain");
        Assembly assembly = Assembly.Load("Clatter.Core");
        Type material = assembly.GetType("Clatter.Core.ImpactMaterial", true);
        byte primary = Convert.ToByte(Enum.Parse(material, args[1], false));
        byte secondary = Convert.ToByte(Enum.Parse(material, args[2], false));
        double speed = double.Parse(args[3], CultureInfo.InvariantCulture);
        double mass = double.Parse(args[4], CultureInfo.InvariantCulture);
        int seed = int.Parse(args[5], CultureInfo.InvariantCulture);
        int rate = int.Parse(args[6], CultureInfo.InvariantCulture);
        double gain = double.Parse(args[7], CultureInfo.InvariantCulture);
        MethodInfo method = assembly.GetType("Clatter.Core.ExternalEntryPoint", true).GetMethod("GetAudio");
        byte[] audio = (byte[])method.Invoke(null, new object[] {
            primary, .2, .2, mass, secondary, .5, .1, 100.0,
            speed, (byte)0, (byte)0, -1.0, true, seed, gain, 5.0, true, true, rate
        });
        using (var stream = Console.OpenStandardOutput())
            stream.Write(audio, 0, audio.Length);
        Environment.Exit(0);
    }
}
