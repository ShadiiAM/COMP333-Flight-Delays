I predicted delays mainly from weather and departure time, flagging 27 of the 100 flights (threshold: probability ≥ 0.25).

**Patterns used:**
- **Heavy rain at the origin** (more than about 10 mm) raised delay risk, especially at ATL and BNA.
- **Heavy rain at the destination** (more than about 20 mm, e.g. DTW, LGA, MCO, MIA, ISP, PDX) also raised it.
- **Strong wind** (more than about 20 km/h at the origin, or high wind at the destination) added risk.
- **Late departures** (after about 16:00) were riskier because delays build up through the day.
- **Airlines:** B6, NK, F9 and WN were delayed more often than DL, HA, AS and AA's short hops.
- **Lowest risk:** early-morning departures in clear weather, and short PHX, SMF and HNL flights in dry weather.
- **F1 strategy:** I flag somewhat more flights than the 1-in-5 base rate, because that trade-off usually gives a better F1 score.

```csv
id,delayed,probability
1101,0,0.15
1102,0,0.15
1103,1,0.28
1104,0,0.08
1105,1,0.35
1106,0,0.12
1107,0,0.20
1108,0,0.12
1109,0,0.24
1110,1,0.33
1111,0,0.18
1112,0,0.22
1113,0,0.22
1114,0,0.22
1115,0,0.12
1116,0,0.24
1117,0,0.22
1118,0,0.24
1119,0,0.12
1120,0,0.08
1121,0,0.12
1122,0,0.15
1123,0,0.22
1124,0,0.12
1125,0,0.15
1126,0,0.12
1127,0,0.20
1128,0,0.22
1129,0,0.10
1130,1,0.38
1131,1,0.25
1132,0,0.10
1133,0,0.20
1134,0,0.20
1135,0,0.10
1136,0,0.18
1137,0,0.08
1138,0,0.12
1139,0,0.18
1140,0,0.12
1141,1,0.25
1142,0,0.10
1143,0,0.10
1144,0,0.20
1145,1,0.38
1146,0,0.18
1147,1,0.30
1148,0,0.20
1149,1,0.25
1150,1,0.35
1151,0,0.12
1152,1,0.30
1153,0,0.18
1154,1,0.30
1155,0,0.10
1156,0,0.15
1157,1,0.30
1158,0,0.08
1159,0,0.20
1160,0,0.15
1161,1,0.35
1162,0,0.22
1163,0,0.20
1164,1,0.35
1165,1,0.28
1166,0,0.08
1167,1,0.25
1168,1,0.33
1169,0,0.20
1170,0,0.18
1171,1,0.35
1172,1,0.25
1173,0,0.15
1174,1,0.28
1175,1,0.28
1176,1,0.30
1177,0,0.22
1178,0,0.10
1179,0,0.18
1180,0,0.22
1181,1,0.35
1182,1,0.38
1183,0,0.12
1184,0,0.20
1185,0,0.10
1186,0,0.07
1187,0,0.24
1188,0,0.10
1189,0,0.10
1190,0,0.08
1191,0,0.20
1192,1,0.35
1193,0,0.10
1194,0,0.24
1195,0,0.10
1196,0,0.12
1197,0,0.12
1198,1,0.33
1199,0,0.10
1200,0,0.15
```
