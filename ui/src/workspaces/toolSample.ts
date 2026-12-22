export const weatherTools = [
  {
    type: "function",
    function: {
      name: "weather",
      description: "ดูสภาพอากาศในเมืองที่ระบุ",
      parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] },
    },
  },
];
const samples = ["กรุงเทพ", "เชียงใหม่", "ขอนแก่น", "ภูเก็ต", "อุดรธานี", "ตรัง", "ระยอง", "ลำปาง"].map(
  (city, i) => {
    const temp = 25 + i;
    return JSON.stringify({
      tools: weatherTools,
      messages: [
        { role: "user", content: "ตอนนี้ที่" + city + "อุณหภูมิเท่าไร" },
        {
          role: "assistant",
          content: null,
          tool_calls: [
            {
              type: "function",
              id: "call_1",
              function: { name: "weather", arguments: JSON.stringify({ city }) },
            },
          ],
        },
        { role: "tool", tool_call_id: "call_1", content: JSON.stringify({ celsius: temp }) },
        { role: "assistant", content: "ตอนนี้ที่" + city + "อุณหภูมิ " + temp + " องศาเซลเซียส" },
      ],
    });
  },
);
export const sampleUrl =
  "data:application/x-ndjson;charset=utf-8," + encodeURIComponent(samples.join("\n") + "\n");
