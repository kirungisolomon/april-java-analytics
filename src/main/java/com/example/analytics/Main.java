package com.example.analytics;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

public class Main {
    public static void main(String[] args) {
        try {
            String csv = Files.readString(Path.of("data", "analytics.csv"));
            String[] lines = csv.split("\\r?\\n");

            int rows = lines.length - 1;
            double avgEngagement = 0;
            int totalOrders = 0;

            for (int i = 1; i < lines.length; i++) {
                String[] fields = lines[i].split(",");
                avgEngagement += Double.parseDouble(fields[2]);
                totalOrders += Integer.parseInt(fields[3]);
            }

            avgEngagement = avgEngagement / Math.max(rows, 1);

            System.out.println("April Analytics Summary");
            System.out.println("Rows processed: " + rows);
            System.out.println("Average engagement score: " + String.format("%.2f", avgEngagement));
            System.out.println("Total orders: " + totalOrders);
        } catch (IOException e) {
            e.printStackTrace();
        }
    }
}
