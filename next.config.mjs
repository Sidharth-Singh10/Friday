const dev = process.env.NODE_ENV === "development";
export default {
  ...(dev ? {} : { output: "export" }),
  pageExtensions: dev ? ["js", "jsx"] : ["js"],
  devIndicators: false,
};
