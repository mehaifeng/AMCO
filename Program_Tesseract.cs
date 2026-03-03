using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using OpenCvSharp;
using Tesseract;
using Rect = OpenCvSharp.Rect;

namespace LabelInspectionPoC
{
   public static class LabelLayoutConfig
   {
       public const float MatchThreshold = 0.75f;
       public const int NmsDistance = 100;

       public const int RoiWidth = 1000;
       public const int RoiOffsetX = 0;
       public const int RoiOffsetY = -18;

       public const int Barcode1_OffsetY = -240;
       public const int Barcode1_Height = 240;

       public const int Text1_OffsetY = 0;
       public const int Text1_Height = 450;

       public const int Barcode2_OffsetY = 450;
       public const int Barcode2_Height = 200;

       public const int Text2_OffsetY = 650;
       public const int Text2_Height = 112;
   }

   class MatchCandidate
   {
       public Rect AnchorBox { get; set; }
       public float Score { get; set; }
   }

   class Program_Tesseract
   {
       static void Main(string[] args)
       {
           Directory.SetCurrentDirectory(AppDomain.CurrentDomain.BaseDirectory);

           Console.WriteLine("=== 标签视觉检测预研: Tesseract 完整版 ===");

           // --- Tesseract 配置 ---
           // 请确保你的运行目录下有 tessdata 文件夹及其训练数据
           string tessDataPath = "./tessdata";
           if (!Directory.Exists(tessDataPath))
           {
               Directory.CreateDirectory(tessDataPath);
               Console.WriteLine($"请将 eng.traineddata 放入 {Path.GetFullPath(tessDataPath)} 目录后重新运行。");
               return;
           }

           string sourcePath = Path.Combine("Images", "S2_1.jpg");
           string[] templatePaths = { 
               Path.Combine("Images", "template1.jpg"), 
               Path.Combine("Images", "template2.jpg") 
           };

           if (!File.Exists(sourcePath)) { Console.WriteLine("原图不存在"); return; }

           using Mat sourceMat = Cv2.ImRead(sourcePath, ImreadModes.Color);
           if (sourceMat.Empty()) return;

           using Mat sourceGray = new Mat();
           Cv2.CvtColor(sourceMat, sourceGray, ColorConversionCodes.BGR2GRAY);
           Rect imageBounds = new Rect(0, 0, sourceMat.Width, sourceMat.Height);

           // 1. 初始化条码引擎
           var barcodeReader = new ZXing.Windows.Compatibility.BarcodeReader
           {
               AutoRotate = true,
               Options = new ZXing.Common.DecodingOptions 
               { 
                   TryHarder = true,
                   PossibleFormats = new List<ZXing.BarcodeFormat> { ZXing.BarcodeFormat.CODE_128 }
               }
           };

           // 2. 初始化 Tesseract 引擎
           using var ocrEngine = new TesseractEngine(tessDataPath, "eng", EngineMode.Default);
           ocrEngine.DefaultPageSegMode = PageSegMode.Auto;

           // ==========================================
           // 3. 模板匹配 (完整补全)
           // ==========================================
           List<MatchCandidate> allCandidates = new List<MatchCandidate>();
           foreach (var tPath in templatePaths)
           {
               if (!File.Exists(tPath)) continue;
               using Mat templateMat = Cv2.ImRead(tPath, ImreadModes.Color);
               using Mat templateGray = new Mat();
               Cv2.CvtColor(templateMat, templateGray, ColorConversionCodes.BGR2GRAY);

               using Mat resultMat = new Mat();
               Cv2.MatchTemplate(sourceGray, templateGray, resultMat, TemplateMatchModes.CCoeffNormed);
               resultMat.GetArray<float>(out float[] scores);

               for (int y = 0; y < resultMat.Rows; y++)
               {
                   for (int x = 0; x < resultMat.Cols; x++)
                   {
                       if (scores[y * resultMat.Cols + x] >= LabelLayoutConfig.MatchThreshold)
                       {
                           allCandidates.Add(new MatchCandidate
                           {
                               AnchorBox = new Rect(x, y, templateGray.Width, templateGray.Height),
                               Score = scores[y * resultMat.Cols + x]
                           });
                       }
                   }
               }
           }

           // NMS 去重
           var sortedCandidates = allCandidates.OrderByDescending(c => c.Score).ToList();
           List<MatchCandidate> finalResults = new List<MatchCandidate>();
           foreach (var candidate in sortedCandidates)
           {
               if (!finalResults.Any(confirmed => 
                   Math.Abs(candidate.AnchorBox.X - confirmed.AnchorBox.X) < LabelLayoutConfig.NmsDistance &&
                   Math.Abs(candidate.AnchorBox.Y - confirmed.AnchorBox.Y) < LabelLayoutConfig.NmsDistance))
               {
                   finalResults.Add(candidate);
               }
           }

           Console.WriteLine($"\n共定位到 {finalResults.Count} 个标签，开始解析...");

           Stopwatch stopwatch = new Stopwatch();

           for (int i = 0; i < finalResults.Count; i++)
           {
               stopwatch.Restart();
               var match = finalResults[i];
               int ax = match.AnchorBox.X;
               int ay = match.AnchorBox.Y;

               Rect barcode1Rect = new Rect(ax + LabelLayoutConfig.RoiOffsetX, ay + LabelLayoutConfig.RoiOffsetY + LabelLayoutConfig.Barcode1_OffsetY, LabelLayoutConfig.RoiWidth, LabelLayoutConfig.Barcode1_Height) & imageBounds;
               Rect text1Rect = new Rect(ax + LabelLayoutConfig.RoiOffsetX, ay + LabelLayoutConfig.RoiOffsetY + LabelLayoutConfig.Text1_OffsetY, LabelLayoutConfig.RoiWidth, LabelLayoutConfig.Text1_Height) & imageBounds;
               Rect barcode2Rect = new Rect(ax + LabelLayoutConfig.RoiOffsetX, ay + LabelLayoutConfig.RoiOffsetY + LabelLayoutConfig.Barcode2_OffsetY, LabelLayoutConfig.RoiWidth, LabelLayoutConfig.Barcode2_Height) & imageBounds;
               Rect text2Rect = new Rect(ax + LabelLayoutConfig.RoiOffsetX, ay + LabelLayoutConfig.RoiOffsetY + LabelLayoutConfig.Text2_OffsetY, LabelLayoutConfig.RoiWidth, LabelLayoutConfig.Text2_Height) & imageBounds;

               // Tesseract 在 CPU 负载较低，此处采用串行以确保引擎状态安全
               string b1 = DecodeBarcode(sourceMat, barcode1Rect, barcodeReader);
               string b2 = DecodeBarcode(sourceMat, barcode2Rect, barcodeReader);
               string t1 = DecodeTextTesseract(sourceMat, text1Rect, ocrEngine);
               string t2 = DecodeTextTesseract(sourceMat, text2Rect, ocrEngine);

               stopwatch.Stop();

               Console.WriteLine($"\n--- 标签 #{i + 1} 解析报告 (置信度: {match.Score:F2}) ---");
               Console.WriteLine($"[顶部条码]: {b1}\n[主体文字]: {t1}\n[底部条码]: {b2}\n[底部文字]: {t2}");
               Console.WriteLine($"[标签总耗时]: {stopwatch.ElapsedMilliseconds} ms");

               // 绘图预览
               Cv2.Rectangle(sourceMat, barcode1Rect, Scalar.Red, 2);
               Cv2.Rectangle(sourceMat, text1Rect, Scalar.Blue, 2);
               Cv2.Rectangle(sourceMat, barcode2Rect, Scalar.Orange, 2);
               Cv2.Rectangle(sourceMat, text2Rect, Scalar.Purple, 2);
               Cv2.PutText(sourceMat, $"#{i + 1}", new Point(ax - 40, ay), HersheyFonts.HersheySimplex, 1.2, Scalar.Green, 3);
           }

           Cv2.ImWrite("tesseract_parsed_preview.jpg", sourceMat);
           Console.WriteLine("\n运行结束，结果图已保存为 tesseract_parsed_preview.jpg");
           Console.ReadKey();
       }

       static string DecodeTextTesseract(Mat source, Rect rect, TesseractEngine engine)
       {
           if (rect.Width <= 0 || rect.Height <= 0) return "【区域越界】";
           
           using Mat roi = new Mat(source, rect);
           // Tesseract 识别前先转灰度
           using Mat roiGray = new Mat();
           Cv2.CvtColor(roi, roiGray, ColorConversionCodes.BGR2GRAY);

           // 修复编译错误：将 Mat 编码为内存字节流，通过 Pix.LoadFromMemory 加载
           // 这种方式最稳定，且不依赖特定平台的 Bitmap 扩展
           byte[] imageBytes = roiGray.ToBytes(".bmp");
           using var pix = Pix.LoadFromMemory(imageBytes);
           using var page = engine.Process(pix);
           
           string rawText = page.GetText()?.Trim() ?? "【未读出】";
           return rawText.Replace("\n", " | ").Replace("\r", "");
       }

       static string DecodeBarcode(Mat source, Rect rect, ZXing.Windows.Compatibility.BarcodeReader reader)
       {
           if (rect.Width <= 0 || rect.Height <= 0) return "【区域越界】";
           using Mat roi = new Mat(source, rect);
           using Mat roiGray = new Mat();
           Cv2.CvtColor(roi, roiGray, ColorConversionCodes.BGR2GRAY);
           
           int width = roiGray.Width, height = roiGray.Height;
           byte[] pixelData = new byte[width * height];
           System.Runtime.InteropServices.Marshal.Copy(roiGray.Data, pixelData, 0, pixelData.Length);
           var zxingSource = new ZXing.RGBLuminanceSource(pixelData, width, height, ZXing.RGBLuminanceSource.BitmapFormat.Gray8);
           return reader.Decode(zxingSource)?.Text ?? "【未读出】";
       }
   }
}
