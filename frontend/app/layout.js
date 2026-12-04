import "./globals.css";

export const metadata = {
  title: "Prod_RAG",
  description: "Hybrid-search RAG with grounded, verified citations",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
