/** @type {import('next').NextConfig} */
const nextConfig = {
  // Standalone output only for the Docker image (set in frontend/Dockerfile);
  // `npm run dev` / `npm start` work normally without it.
  output: process.env.NEXT_STANDALONE === "1" ? "standalone" : undefined,
  reactStrictMode: true,
};

export default nextConfig;
