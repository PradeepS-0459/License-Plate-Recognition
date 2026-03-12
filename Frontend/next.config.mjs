/** @type {import('next').NextConfig} */
const nextConfig = {
  // Allow large file uploads (up to 500MB) through the proxy
  experimental: {
    serverActions: {
      bodySizeLimit: "500mb",
    },
  },
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: "http://localhost:8000/api/:path*",
      },
    ];
  },
};

export default nextConfig;
