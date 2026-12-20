# Intelligent DNS Resolver Selection Using Adaptive Algorithms and PCAP-Based Network Performance Analysis

## Overview

The Domain Name System (DNS) plays a crucial role in translating human-readable domain names into IP addresses. However, DNS resolver performance can vary depending on network conditions, response times and availability.

This project explores an intelligent approach to DNS resolver selection using adaptive algorithms and PCAP-based network traffic analysis.

By analysing captured network packets, the system investigates DNS communication patterns and performance characteristics to support informed resolver selection.

## Objectives

- Analyse DNS traffic using PCAP (Packet Capture) files.
- Extract relevant information from DNS packets.
- Evaluate DNS resolver performance under different network conditions.
- Explore adaptive algorithms for intelligent resolver selection.
- Visualize network performance metrics through an interactive dashboard.

## Key Features

- **PCAP Analysis:** Process packet capture files to examine network traffic.
- **DNS Traffic Identification:** Identify and analyse DNS-related communication.
- **Performance Evaluation:** Examine resolver performance using relevant network metrics.
- **Adaptive Resolver Selection:** Explore algorithmic approaches for selecting suitable DNS resolvers.
- **Interactive Dashboard:** Present network analysis and performance insights through a Streamlit interface.

## Methodology

1. **Packet Capture:** Obtain network traffic captures in PCAP or PCAPNG format.
2. **Packet Validation:** Validate and inspect captured network data before analysis.
3. **DNS Extraction:** Identify DNS packets and extract relevant communication details.
4. **Performance Analysis:** Evaluate available metrics such as response time, packet loss and resolver availability, where measurable.
5. **Adaptive Selection:** Apply adaptive algorithms to compare resolver performance and select a suitable resolver.
6. **Visualization:** Present the analysis through an interactive dashboard.

## Technologies Used

- Python
- Streamlit
- PCAP Analysis
- DNS Protocol
- Network Traffic Analysis
- Data Visualization

## Project Structure

```text
Intelligent-DNS-Resolver/
│
├── data/
│   └── sample/
│
├── src/
│   ├── pcap_analysis.py
│   ├── dns_analysis.py
│   └── resolver_selection.py
│
├── dashboard/
│   └── app.py
│
├── results/
├── screenshots/
│
├── README.md
├── requirements.txt
└── .gitignore
```

*The structure above is illustrative. Update it to match the actual implementation.*

## Performance Evaluation

The project investigates DNS resolver behaviour using network traffic measurements and comparative analysis.

Evaluation can include:
- DNS response time.
- Resolver availability.
- Packet loss.
- Performance variation across network conditions.

## Future Scope

- Real-time DNS traffic monitoring.
- Integration of additional adaptive selection algorithms.
- Testing across different network environments.
- Improved resolver reliability and failure handling.
- More comprehensive network performance visualization.

## Academic Context

Developed as part of the Computer Networks (CN) end-semester project at Amrita Vishwa Vidyapeetham.

## Author

Divakarla Surya Sanjeev
